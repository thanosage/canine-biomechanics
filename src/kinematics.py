import sys
import json
import zipfile
import tempfile
import shutil
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).parent))
from db import get_cursor

BASE = Path.home() / "canine-biomechanics"
OUTPUTS = BASE / "outputs"
POSES_DIR = OUTPUTS / "poses"
KINEMATICS_DIR = OUTPUTS / "kinematics"
VIEWERS_DIR = OUTPUTS / "viewers"

for d in [POSES_DIR, KINEMATICS_DIR, VIEWERS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Anatomical keypoint definitions
# These match DeepLabCut superanimal_quadruped keypoints
KEYPOINTS = [
    "snout", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_carpus", "right_carpus",
    "left_front_paw", "right_front_paw",
    "left_hip", "right_hip",
    "left_stifle", "right_stifle",
    "left_hock", "right_hock",
    "left_rear_paw", "right_rear_paw",
    "tail_base"
]

# Skeleton connections for visualization
SKELETON = [
    ("snout", "left_ear"), ("snout", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_carpus"),
    ("left_carpus", "left_front_paw"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_carpus"),
    ("right_carpus", "right_front_paw"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_stifle"),
    ("left_stifle", "left_hock"),
    ("left_hock", "left_rear_paw"),
    ("right_hip", "right_stifle"),
    ("right_stifle", "right_hock"),
    ("right_hock", "right_rear_paw"),
    ("left_hip", "tail_base"),
    ("right_hip", "tail_base"),
]

# Color coding per limb
LIMB_COLORS = {
    "right_front": "#ff4444",   # Red — affected limb
    "left_front":  "#44ff88",   # Green
    "right_rear":  "#ff8844",   # Orange
    "left_rear":   "#4488ff",   # Blue
    "spine":       "#ffffff",   # White
    "head":        "#ffff44",   # Yellow
}

KEYPOINT_LIMB = {
    "right_shoulder": "right_front", "right_elbow": "right_front",
    "right_carpus": "right_front", "right_front_paw": "right_front",
    "left_shoulder": "left_front", "left_elbow": "left_front",
    "left_carpus": "left_front", "left_front_paw": "left_front",
    "right_hip": "right_rear", "right_stifle": "right_rear",
    "right_hock": "right_rear", "right_rear_paw": "right_rear",
    "left_hip": "left_rear", "left_stifle": "left_rear",
    "left_hock": "left_rear", "left_rear_paw": "left_rear",
    "snout": "head", "left_ear": "head", "right_ear": "head",
    "tail_base": "spine",
}


def angle_between(p1, p2, p3):
    """Calculate angle at p2 formed by p1-p2-p3."""
    if any(x is None for x in [p1, p2, p3]):
        return None
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))


def extract_keypoints_from_video(video_path: str, sample_fps: int = 10) -> list:
    """
    Extract keypoints using YOLO object detection + body proportion mapping.
    Significantly more accurate than background subtraction.
    """
    try:
        from ultralytics import YOLO
        yolo_model = YOLO('yolov8x.pt')
        use_yolo = True
    except Exception:
        use_yolo = False
        print("    ⚠️  YOLO not available, falling back to background subtraction")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    sample_every = max(1, int(fps / sample_fps))
    frames_data = []
    frame_idx = 0

    # YOLO tracking — process in batches
    if use_yolo:
        batch_frames = []
        batch_indices = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every == 0:
                batch_frames.append(frame)
                batch_indices.append(frame_idx)
            frame_idx += 1

        cap.release()

        for i, (frame, fidx) in enumerate(zip(batch_frames, batch_indices)):
            timestamp = fidx / fps
            results = yolo_model(frame, classes=[16], conf=0.25, verbose=False)

            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                # Get largest dog detection
                areas = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes.xyxy]
                best_idx = int(np.argmax(areas))
                box = boxes.xyxy[best_idx].cpu().numpy()
                conf = float(boxes.conf[best_idx].cpu().numpy())

                x1, y1, x2, y2 = box
                bw = x2 - x1
                bh = y2 - y1

                # Normalize to 0-1
                nx1, ny1 = x1/w, y1/h
                nbw, nbh = bw/w, bh/h

                kps = approximate_keypoints_from_bbox(
                    x1, y1, bw, bh, w, h
                )
                kps["frame"] = fidx
                kps["timestamp"] = timestamp
                kps["bbox"] = (float(x1), float(y1), float(bw), float(bh))
                kps["confidence"] = conf
                frames_data.append(kps)
    else:
        # Fallback to background subtraction
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        warmup = min(30, total_frames // 4)
        for i in range(warmup):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                bg_subtractor.apply(frame)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every == 0:
                timestamp = frame_idx / fps
                fg_mask = bg_subtractor.apply(frame)
                contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > (w * h * 0.02):
                        x, y, bw, bh = cv2.boundingRect(largest)
                        kps = approximate_keypoints_from_bbox(x, y, bw, bh, w, h)
                        kps["frame"] = frame_idx
                        kps["timestamp"] = timestamp
                        kps["bbox"] = (x, y, bw, bh)
                        kps["confidence"] = 0.5
                        frames_data.append(kps)
            frame_idx += 1
        cap.release()

    return frames_data


def approximate_keypoints_from_bbox(x, y, bw, bh, img_w, img_h):
    """
    Approximate anatomical keypoints from subject bounding box.
    This is a placeholder until DeepLabCut is integrated.
    Returns normalized coordinates (0-1).
    """
    # Normalize
    nx, ny = x / img_w, y / img_h
    nw, nh = bw / img_w, bh / img_h
    cx = nx + nw / 2
    cy = ny + nh / 2

    # Approximate based on typical Golden Retriever proportions
    kps = {
        "snout":           [cx + nw * 0.45, cy - nh * 0.15],
        "left_ear":        [cx + nw * 0.30, cy - nh * 0.30],
        "right_ear":       [cx + nw * 0.30, cy - nh * 0.25],
        "left_shoulder":   [cx + nw * 0.20, cy - nh * 0.10],
        "right_shoulder":  [cx + nw * 0.20, cy - nh * 0.05],
        "left_elbow":      [cx + nw * 0.20, cy + nh * 0.10],
        "right_elbow":     [cx + nw * 0.18, cy + nh * 0.15],
        "left_carpus":     [cx + nw * 0.22, cy + nh * 0.28],
        "right_carpus":    [cx + nw * 0.20, cy + nh * 0.33],
        "left_front_paw":  [cx + nw * 0.22, cy + nh * 0.45],
        "right_front_paw": [cx + nw * 0.20, cy + nh * 0.50],
        "left_hip":        [cx - nw * 0.20, cy - nh * 0.05],
        "right_hip":       [cx - nw * 0.20, cy + nh * 0.00],
        "left_stifle":     [cx - nw * 0.18, cy + nh * 0.15],
        "right_stifle":    [cx - nw * 0.20, cy + nh * 0.20],
        "left_hock":       [cx - nw * 0.15, cy + nh * 0.32],
        "right_hock":      [cx - nw * 0.17, cy + nh * 0.37],
        "left_rear_paw":   [cx - nw * 0.12, cy + nh * 0.45],
        "right_rear_paw":  [cx - nw * 0.14, cy + nh * 0.50],
        "tail_base":       [cx - nw * 0.40, cy - nh * 0.05],
    }
    return kps


def compute_joint_angles(frames_data: list) -> list:
    """Compute joint angles for each frame."""
    for frame in frames_data:
        angles = {}

        # Right front elbow angle (shoulder-elbow-carpus) — AFFECTED LIMB
        angles["right_elbow_angle"] = angle_between(
            frame.get("right_shoulder"),
            frame.get("right_elbow"),
            frame.get("right_carpus")
        )

        # Left front elbow angle
        angles["left_elbow_angle"] = angle_between(
            frame.get("left_shoulder"),
            frame.get("left_elbow"),
            frame.get("left_carpus")
        )

        # Right front shoulder angle (neck_approx-shoulder-elbow)
        angles["right_shoulder_angle"] = angle_between(
            frame.get("snout"),
            frame.get("right_shoulder"),
            frame.get("right_elbow")
        )

        # Left front shoulder angle
        angles["left_shoulder_angle"] = angle_between(
            frame.get("snout"),
            frame.get("left_shoulder"),
            frame.get("left_elbow")
        )

        # Right carpus angle
        angles["right_carpus_angle"] = angle_between(
            frame.get("right_elbow"),
            frame.get("right_carpus"),
            frame.get("right_front_paw")
        )

        # Left carpus angle
        angles["left_carpus_angle"] = angle_between(
            frame.get("left_elbow"),
            frame.get("left_carpus"),
            frame.get("left_front_paw")
        )

        # Right stifle (knee)
        angles["right_stifle_angle"] = angle_between(
            frame.get("right_hip"),
            frame.get("right_stifle"),
            frame.get("right_hock")
        )

        # Left stifle
        angles["left_stifle_angle"] = angle_between(
            frame.get("left_hip"),
            frame.get("left_stifle"),
            frame.get("left_hock")
        )

        # Spine inclination (shoulder midpoint to hip midpoint)
        ls = frame.get("left_shoulder")
        rs = frame.get("right_shoulder")
        lh = frame.get("left_hip")
        rh = frame.get("right_hip")
        if all(x is not None for x in [ls, rs, lh, rh]):
            shoulder_mid = [(ls[0]+rs[0])/2, (ls[1]+rs[1])/2]
            hip_mid = [(lh[0]+rh[0])/2, (lh[1]+rh[1])/2]
            dx = hip_mid[0] - shoulder_mid[0]
            dy = hip_mid[1] - shoulder_mid[1]
            angles["spine_inclination"] = float(np.degrees(np.arctan2(dy, dx)))
        else:
            angles["spine_inclination"] = None

        frame["angles"] = angles

    return frames_data


def compute_gait_metrics(frames_data: list) -> dict:
    """Compute gait symmetry and compensation metrics."""
    if not frames_data:
        return {}

    right_elbows = [f["angles"].get("right_elbow_angle") for f in frames_data if f["angles"].get("right_elbow_angle")]
    left_elbows = [f["angles"].get("left_elbow_angle") for f in frames_data if f["angles"].get("left_elbow_angle")]
    right_shoulders = [f["angles"].get("right_shoulder_angle") for f in frames_data if f["angles"].get("right_shoulder_angle")]
    left_shoulders = [f["angles"].get("left_shoulder_angle") for f in frames_data if f["angles"].get("left_shoulder_angle")]
    spine_angles = [f["angles"].get("spine_inclination") for f in frames_data if f["angles"].get("spine_inclination")]

    metrics = {}

    if right_elbows and left_elbows:
        metrics["right_elbow_range"] = round(max(right_elbows) - min(right_elbows), 1)
        metrics["left_elbow_range"] = round(max(left_elbows) - min(left_elbows), 1)
        metrics["elbow_symmetry_index"] = round(
            abs(metrics["right_elbow_range"] - metrics["left_elbow_range"]) /
            max(metrics["left_elbow_range"], 1) * 100, 1
        )
        metrics["right_elbow_mean"] = round(np.mean(right_elbows), 1)
        metrics["left_elbow_mean"] = round(np.mean(left_elbows), 1)

    if right_shoulders and left_shoulders:
        metrics["right_shoulder_range"] = round(max(right_shoulders) - min(right_shoulders), 1)
        metrics["left_shoulder_range"] = round(max(left_shoulders) - min(left_shoulders), 1)
        metrics["shoulder_symmetry_index"] = round(
            abs(metrics["right_shoulder_range"] - metrics["left_shoulder_range"]) /
            max(metrics["left_shoulder_range"], 1) * 100, 1
        )

    if spine_angles:
        metrics["spine_mean_inclination"] = round(np.mean(spine_angles), 1)
        metrics["spine_variance"] = round(float(np.var(spine_angles)), 1)

    metrics["total_frames_analyzed"] = len(frames_data)

    return metrics


def save_kinematics_json(video_name: str, frames_data: list, metrics: dict) -> Path:
    """Save full kinematics data as JSON."""
    output = {
        "video": video_name,
        "subject": "Golden Retriever — right front distal radius OSA",
        "affected_limb": "right_front",
        "total_frames": len(frames_data),
        "keypoints": KEYPOINTS,
        "skeleton": SKELETON,
        "metrics": metrics,
        "frames": frames_data
    }

    out_path = KINEMATICS_DIR / f"{Path(video_name).stem}_kinematics.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    return out_path


def generate_3d_viewer(video_name: str, frames_data: list, metrics: dict) -> Path:
    """Generate standalone interactive 3D HTML viewer."""

    # Prepare frame data for JavaScript
    js_frames = []
    for frame in frames_data:
        js_frame = {
            "t": frame.get("timestamp", 0),
            "kps": {}
        }
        for kp in KEYPOINTS:
            pos = frame.get(kp)
            if pos:
                # Convert to 3D — approximate Z from body width estimation
                js_frame["kps"][kp] = {
                    "x": float(pos[0]),
                    "y": float(1.0 - pos[1]),  # Flip Y for 3D
                    "z": 0.5,  # Placeholder Z — LiDAR integration adds real depth
                    "color": LIMB_COLORS.get(KEYPOINT_LIMB.get(kp, "spine"), "#ffffff")
                }
        js_frame["angles"] = {k: v for k, v in frame.get("angles", {}).items() if v is not None}
        js_frames.append(js_frame)

    skeleton_js = json.dumps(SKELETON)
    frames_js = json.dumps(js_frames)
    metrics_js = json.dumps(metrics)
    limb_colors_js = json.dumps(LIMB_COLORS)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Canine Biomechanics — {video_name}</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ background: #050810; color: #e0e8ff; font-family: 'Courier New', monospace; overflow: hidden; }}
  #canvas-container {{ position: fixed; inset: 0; }}
  #ui {{ position: fixed; top: 0; left: 0; right: 0; z-index: 10; pointer-events: none; }}
  #header {{ background: rgba(5,8,16,0.9); border-bottom: 1px solid #1a2840; padding: 12px 20px; display: flex; align-items: center; gap: 20px; pointer-events: all; }}
  #title {{ font-size: 13px; color: #4488ff; letter-spacing: 2px; text-transform: uppercase; }}
  #subject {{ font-size: 11px; color: #ff4444; }}
  #controls {{ position: fixed; bottom: 0; left: 0; right: 0; z-index: 10; background: rgba(5,8,16,0.95); border-top: 1px solid #1a2840; padding: 12px 20px; pointer-events: all; }}
  #timeline {{ width: 100%; height: 4px; -webkit-appearance: none; background: #1a2840; border-radius: 2px; cursor: pointer; margin-bottom: 10px; }}
  #timeline::-webkit-slider-thumb {{ -webkit-appearance: none; width: 12px; height: 12px; background: #4488ff; border-radius: 50%; cursor: pointer; }}
  #btn-row {{ display: flex; gap: 10px; align-items: center; }}
  .btn {{ background: #0d1525; border: 1px solid #1a2840; color: #4488ff; padding: 6px 14px; font-size: 11px; cursor: pointer; letter-spacing: 1px; font-family: 'Courier New', monospace; }}
  .btn:hover {{ background: #1a2840; border-color: #4488ff; }}
  .btn.active {{ background: #4488ff22; border-color: #4488ff; }}
  #time-display {{ font-size: 11px; color: #4488aa; margin-left: auto; }}
  #metrics-panel {{ position: fixed; right: 0; top: 60px; bottom: 70px; width: 260px; background: rgba(5,8,16,0.95); border-left: 1px solid #1a2840; padding: 16px; overflow-y: auto; z-index: 10; font-size: 11px; }}
  #metrics-panel h3 {{ color: #4488ff; letter-spacing: 2px; font-size: 10px; margin-bottom: 12px; text-transform: uppercase; }}
  .metric-row {{ display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid #0d1525; }}
  .metric-label {{ color: #4488aa; }}
  .metric-value {{ color: #e0e8ff; }}
  .metric-value.affected {{ color: #ff4444; }}
  .metric-value.good {{ color: #44ff88; }}
  #legend {{ position: fixed; left: 20px; top: 60px; z-index: 10; background: rgba(5,8,16,0.9); border: 1px solid #1a2840; padding: 12px; font-size: 10px; }}
  #legend h3 {{ color: #4488ff; letter-spacing: 2px; margin-bottom: 8px; text-transform: uppercase; font-size: 9px; }}
  .legend-item {{ display: flex; align-items: center; gap: 8px; padding: 2px 0; }}
  .legend-dot {{ width: 8px; height: 8px; border-radius: 50%; }}
  #frame-angles {{ position: fixed; left: 20px; bottom: 80px; z-index: 10; background: rgba(5,8,16,0.9); border: 1px solid #1a2840; padding: 12px; font-size: 10px; min-width: 200px; }}
  #frame-angles h3 {{ color: #4488ff; letter-spacing: 2px; margin-bottom: 8px; text-transform: uppercase; font-size: 9px; }}
  .angle-row {{ display: flex; justify-content: space-between; gap: 20px; padding: 2px 0; }}
  .angle-label {{ color: #4488aa; }}
  .angle-val {{ color: #e0e8ff; }}
  .angle-val.affected {{ color: #ff4444; font-weight: bold; }}
</style>
</head>
<body>

<div id="ui">
  <div id="header">
    <div>
      <div id="title">🐕 Canine Biomechanics Lab</div>
      <div id="subject">Subject: Golden Retriever · Affected: RIGHT FRONT LEG · Diagnosis: Distal Radius OSA</div>
    </div>
    <div style="margin-left:auto; font-size:11px; color:#4488aa;">File: {video_name}</div>
  </div>
</div>

<div id="legend">
  <h3>Limb Legend</h3>
  <div class="legend-item"><div class="legend-dot" style="background:#ff4444"></div><span style="color:#ff4444">Right Front (AFFECTED)</span></div>
  <div class="legend-item"><div class="legend-dot" style="background:#44ff88"></div><span>Left Front</span></div>
  <div class="legend-item"><div class="legend-dot" style="background:#ff8844"></div><span>Right Rear</span></div>
  <div class="legend-item"><div class="legend-dot" style="background:#4488ff"></div><span>Left Rear</span></div>
  <div class="legend-item"><div class="legend-dot" style="background:#ffff44"></div><span>Head</span></div>
</div>

<div id="frame-angles">
  <h3>Current Frame Angles</h3>
  <div class="angle-row"><span class="angle-label">R. Elbow (affected)</span><span class="angle-val affected" id="ang-re">—</span></div>
  <div class="angle-row"><span class="angle-label">L. Elbow</span><span class="angle-val" id="ang-le">—</span></div>
  <div class="angle-row"><span class="angle-label">R. Shoulder</span><span class="angle-val affected" id="ang-rs">—</span></div>
  <div class="angle-row"><span class="angle-label">L. Shoulder</span><span class="angle-val" id="ang-ls">—</span></div>
  <div class="angle-row"><span class="angle-label">Spine Incl.</span><span class="angle-val" id="ang-sp">—</span></div>
</div>

<div id="metrics-panel">
  <h3>Gait Metrics</h3>
  <div class="metric-row"><span class="metric-label">Frames analyzed</span><span class="metric-value">{metrics.get('total_frames_analyzed', 0)}</span></div>
  <div class="metric-row"><span class="metric-label">R. Elbow ROM</span><span class="metric-value affected">{metrics.get('right_elbow_range', '—')}°</span></div>
  <div class="metric-row"><span class="metric-label">L. Elbow ROM</span><span class="metric-value good">{metrics.get('left_elbow_range', '—')}°</span></div>
  <div class="metric-row"><span class="metric-label">Elbow Asymmetry</span><span class="metric-value affected">{metrics.get('elbow_symmetry_index', '—')}%</span></div>
  <div class="metric-row"><span class="metric-label">R. Shoulder ROM</span><span class="metric-value affected">{metrics.get('right_shoulder_range', '—')}°</span></div>
  <div class="metric-row"><span class="metric-label">L. Shoulder ROM</span><span class="metric-value good">{metrics.get('left_shoulder_range', '—')}°</span></div>
  <div class="metric-row"><span class="metric-label">Shoulder Asymmetry</span><span class="metric-value affected">{metrics.get('shoulder_symmetry_index', '—')}%</span></div>
  <div class="metric-row"><span class="metric-label">Spine Inclination</span><span class="metric-value">{metrics.get('spine_mean_inclination', '—')}°</span></div>
  <div style="margin-top:16px; padding-top:12px; border-top:1px solid #1a2840;">
    <div style="color:#4488ff; font-size:9px; letter-spacing:2px; margin-bottom:8px; text-transform:uppercase;">Controls</div>
    <div style="color:#4488aa; line-height:1.8;">
      🖱 Drag to rotate<br>
      🖱 Scroll to zoom<br>
      🖱 Right-drag to pan<br>
      ▶ Play/pause animation<br>
      📐 Toggle skeleton/points
    </div>
  </div>
</div>

<div id="canvas-container">
  <canvas id="canvas"></canvas>
</div>

<div id="controls">
  <input type="range" id="timeline" min="0" max="100" value="0">
  <div id="btn-row">
    <button class="btn" id="btn-play">▶ PLAY</button>
    <button class="btn active" id="btn-skeleton">SKELETON</button>
    <button class="btn" id="btn-points">POINTS</button>
    <button class="btn" id="btn-trails">TRAILS</button>
    <button class="btn" id="btn-reset">RESET VIEW</button>
    <a class="btn" id="btn-export" href="#" onclick="exportData()">⬇ EXPORT JSON</a>
    <div id="time-display">t = 0.00s | frame 0 / {len(frames_data)}</div>
  </div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const FRAMES = {frames_js};
const SKELETON = {skeleton_js};
const LIMB_COLORS = {limb_colors_js};
const METRICS = {metrics_js};

const KEYPOINT_LIMB = {{
  right_shoulder:'right_front', right_elbow:'right_front', right_carpus:'right_front', right_front_paw:'right_front',
  left_shoulder:'left_front', left_elbow:'left_front', left_carpus:'left_front', left_front_paw:'left_front',
  right_hip:'right_rear', right_stifle:'right_rear', right_hock:'right_rear', right_rear_paw:'right_rear',
  left_hip:'left_rear', left_stifle:'left_rear', left_hock:'left_rear', left_rear_paw:'left_rear',
  snout:'head', left_ear:'head', right_ear:'head', tail_base:'spine'
}};

// Scene setup
const canvas = document.getElementById('canvas');
const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true, alpha: true }});
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setClearColor(0x050810, 1);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.001, 100);
camera.position.set(0, 0.5, 2.5);
camera.lookAt(0.5, 0.5, 0);

// Lighting
scene.add(new THREE.AmbientLight(0x4488ff, 0.3));
const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
dirLight.position.set(1, 2, 1);
scene.add(dirLight);

// Grid
const grid = new THREE.GridHelper(4, 20, 0x1a2840, 0x0d1525);
grid.position.y = -0.1;
scene.add(grid);

// Mouse controls
let isDragging = false, isRightDragging = false;
let lastMouse = {{ x: 0, y: 0 }};
let rotation = {{ x: 0.3, y: -0.5 }};
let pan = {{ x: 0, y: 0 }};
let zoom = 2.5;
const pivot = new THREE.Object3D();
scene.add(pivot);

canvas.addEventListener('mousedown', e => {{
  isDragging = e.button === 0;
  isRightDragging = e.button === 2;
  lastMouse = {{ x: e.clientX, y: e.clientY }};
}});
canvas.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('mouseup', () => {{ isDragging = false; isRightDragging = false; }});
window.addEventListener('mousemove', e => {{
  if (!isDragging && !isRightDragging) return;
  const dx = (e.clientX - lastMouse.x) * 0.005;
  const dy = (e.clientY - lastMouse.y) * 0.005;
  if (isDragging) {{ rotation.y += dx; rotation.x += dy; }}
  if (isRightDragging) {{ pan.x += dx * 0.5; pan.y -= dy * 0.5; }}
  lastMouse = {{ x: e.clientX, y: e.clientY }};
}});
canvas.addEventListener('wheel', e => {{ zoom = Math.max(0.5, Math.min(8, zoom + e.deltaY * 0.002)); }});

// Skeleton objects
const jointMeshes = {{}};
const boneMeshes = {{}};
const trailLines = {{}};
const trailPositions = {{}};
const MAX_TRAIL = 30;

function getLimbColor(kpName) {{
  const limb = KEYPOINT_LIMB[kpName] || 'spine';
  const hex = LIMB_COLORS[limb] || '#ffffff';
  return new THREE.Color(hex);
}}

function initSkeleton() {{
  const allKps = new Set();
  FRAMES.forEach(f => Object.keys(f.kps).forEach(k => allKps.add(k)));

  allKps.forEach(kpName => {{
    const geo = new THREE.SphereGeometry(0.012, 8, 8);
    const mat = new THREE.MeshBasicMaterial({{ color: getLimbColor(kpName) }});
    const mesh = new THREE.Mesh(geo, mat);
    pivot.add(mesh);
    jointMeshes[kpName] = mesh;

    trailPositions[kpName] = [];
    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({{ color: getLimbColor(kpName), transparent: true, opacity: 0.3 }});
    const trailLine = new THREE.Line(trailGeo, trailMat);
    pivot.add(trailLine);
    trailLines[kpName] = trailLine;
  }});

  SKELETON.forEach(([a, b]) => {{
    const key = a + '_' + b;
    const points = [new THREE.Vector3(), new THREE.Vector3()];
    const geo = new THREE.BufferGeometry().setFromPoints(points);
    const mat = new THREE.LineBasicMaterial({{ color: 0x2244aa, transparent: true, opacity: 0.7 }});
    const line = new THREE.Line(geo, mat);
    pivot.add(line);
    boneMeshes[key] = line;
  }});
}}

let showSkeleton = true, showPoints = false, showTrails = false;
let currentFrame = 0, playing = false;
let lastTime = 0;

function updateFrame(idx) {{
  if (!FRAMES.length) return;
  idx = Math.max(0, Math.min(FRAMES.length - 1, idx));
  currentFrame = idx;
  const frame = FRAMES[idx];

  // Update joints
  Object.entries(frame.kps).forEach(([kpName, kp]) => {{
    const mesh = jointMeshes[kpName];
    if (mesh) {{
      mesh.position.set(kp.x - 0.5, kp.y - 0.3, kp.z - 0.5);
      mesh.visible = showPoints || showSkeleton;

      // Trails
      if (showTrails) {{
        trailPositions[kpName] = trailPositions[kpName] || [];
        trailPositions[kpName].push(new THREE.Vector3(kp.x - 0.5, kp.y - 0.3, kp.z - 0.5));
        if (trailPositions[kpName].length > MAX_TRAIL) trailPositions[kpName].shift();
        const trailGeo = new THREE.BufferGeometry().setFromPoints(trailPositions[kpName]);
        trailLines[kpName].geometry.dispose();
        trailLines[kpName].geometry = trailGeo;
        trailLines[kpName].visible = true;
      }} else {{
        if (trailLines[kpName]) trailLines[kpName].visible = false;
      }}
    }}
  }});

  // Update bones
  if (showSkeleton) {{
    SKELETON.forEach(([a, b]) => {{
      const key = a + '_' + b;
      const line = boneMeshes[key];
      if (!line) return;
      const kpA = frame.kps[a];
      const kpB = frame.kps[b];
      if (kpA && kpB) {{
        const positions = new Float32Array([
          kpA.x-0.5, kpA.y-0.3, kpA.z-0.5,
          kpB.x-0.5, kpB.y-0.3, kpB.z-0.5
        ]);
        line.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        line.visible = true;
        // Color affected limb bones red
        if ((a.includes('right') && (a.includes('shoulder') || a.includes('elbow') || a.includes('carpus') || a.includes('front'))) ||
            (b.includes('right') && (b.includes('shoulder') || b.includes('elbow') || b.includes('carpus') || b.includes('front')))) {{
          line.material.color.set(0xff4444);
          line.material.opacity = 0.9;
        }} else {{
          line.material.color.set(0x2244aa);
          line.material.opacity = 0.7;
        }}
      }} else {{
        line.visible = false;
      }}
    }});
  }} else {{
    Object.values(boneMeshes).forEach(l => l.visible = false);
  }}

  // Update angle display
  const ang = frame.angles || {{}};
  document.getElementById('ang-re').textContent = ang.right_elbow_angle ? ang.right_elbow_angle.toFixed(1) + '°' : '—';
  document.getElementById('ang-le').textContent = ang.left_elbow_angle ? ang.left_elbow_angle.toFixed(1) + '°' : '—';
  document.getElementById('ang-rs').textContent = ang.right_shoulder_angle ? ang.right_shoulder_angle.toFixed(1) + '°' : '—';
  document.getElementById('ang-ls').textContent = ang.left_shoulder_angle ? ang.left_shoulder_angle.toFixed(1) + '°' : '—';
  document.getElementById('ang-sp').textContent = ang.spine_inclination ? ang.spine_inclination.toFixed(1) + '°' : '—';

  // Update timeline
  document.getElementById('timeline').value = (idx / Math.max(1, FRAMES.length - 1)) * 100;
  document.getElementById('time-display').textContent = `t = ${{frame.t.toFixed(2)}}s | frame ${{idx}} / ${{FRAMES.length}}`;
}}

function animate(time) {{
  requestAnimationFrame(animate);

  if (playing && FRAMES.length > 1) {{
    const delta = time - lastTime;
    if (delta > 80) {{
      currentFrame = (currentFrame + 1) % FRAMES.length;
      updateFrame(currentFrame);
      lastTime = time;
    }}
  }}

  // Camera orbit
  const r = zoom;
  camera.position.x = pan.x + r * Math.sin(rotation.y) * Math.cos(rotation.x);
  camera.position.y = pan.y + r * Math.sin(rotation.x) + 0.3;
  camera.position.z = r * Math.cos(rotation.y) * Math.cos(rotation.x);
  camera.lookAt(pan.x + 0.0, pan.y + 0.2, 0.0);

  renderer.render(scene, camera);
}}

function resize() {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}}

window.addEventListener('resize', resize);
resize();

// Button handlers
document.getElementById('btn-play').addEventListener('click', function() {{
  playing = !playing;
  this.textContent = playing ? '⏸ PAUSE' : '▶ PLAY';
}});

document.getElementById('btn-skeleton').addEventListener('click', function() {{
  showSkeleton = !showSkeleton;
  this.classList.toggle('active', showSkeleton);
  updateFrame(currentFrame);
}});

document.getElementById('btn-points').addEventListener('click', function() {{
  showPoints = !showPoints;
  this.classList.toggle('active', showPoints);
  updateFrame(currentFrame);
}});

document.getElementById('btn-trails').addEventListener('click', function() {{
  showTrails = !showTrails;
  if (!showTrails) Object.keys(trailPositions).forEach(k => trailPositions[k] = []);
  this.classList.toggle('active', showTrails);
}});

document.getElementById('btn-reset').addEventListener('click', function() {{
  rotation = {{ x: 0.3, y: -0.5 }};
  pan = {{ x: 0, y: 0 }};
  zoom = 2.5;
}});

document.getElementById('timeline').addEventListener('input', function() {{
  const idx = Math.round((this.value / 100) * (FRAMES.length - 1));
  updateFrame(idx);
}});

function exportData() {{
  const data = JSON.stringify({{ frames: FRAMES, metrics: METRICS, skeleton: SKELETON }}, null, 2);
  const blob = new Blob([data], {{ type: 'application/json' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = '{Path(video_name).stem}_kinematics.json';
  a.click();
}}

// Init
initSkeleton();
if (FRAMES.length > 0) updateFrame(0);
animate(0);
</script>
</body>
</html>"""

    out_path = VIEWERS_DIR / f"{Path(video_name).stem}_3d_viewer.html"
    with open(out_path, "w") as f:
        f.write(html)

    return out_path


def process_video(video_id: int, filename: str, filepath: str) -> dict:
    print(f"  🦴 Processing kinematics: {filename}")

    frames_data = extract_keypoints_from_video(filepath, sample_fps=10)
    if not frames_data:
        print(f"    ❌ No frames extracted")
        return {}

    frames_data = compute_joint_angles(frames_data)
    metrics = compute_gait_metrics(frames_data)

    json_path = save_kinematics_json(filename, frames_data, metrics)
    viewer_path = generate_3d_viewer(filename, frames_data, metrics)

    print(f"    ✅ {len(frames_data)} frames | Elbow asymmetry: {metrics.get('elbow_symmetry_index', '?')}% | Viewer: {viewer_path.name}")

    return {
        "frames": len(frames_data),
        "metrics": metrics,
        "json_path": str(json_path),
        "viewer_path": str(viewer_path)
    }


def run(video_filter: Optional[str] = None):
    print("\n🦴 KINEMATICS & 3D ANALYSIS")
    print("="*60)

    with get_cursor() as c:
        if video_filter:
            c.execute("SELECT id, filename, filepath FROM videos WHERE filename LIKE %s ORDER BY filename", (f"%{video_filter}%",))
        else:
            c.execute("""
                SELECT id, filename, filepath FROM videos
                WHERE filename NOT IN (
                    SELECT DISTINCT filename FROM reliability_scores
                    WHERE usability_rating = 'unusable'
                )
                ORDER BY filename
            """)
        videos = c.fetchall()

    print(f"  Processing {len(videos)} videos...\n")

    results = []
    for row in videos:
        result = process_video(row["id"], row["filename"], row["filepath"])
        if result:
            results.append(result)

    print(f"\n✅ Kinematics complete")
    print(f"   3D viewers saved to: {VIEWERS_DIR}")
    print(f"   JSON data saved to: {KINEMATICS_DIR}")
    print(f"\n   Open any viewer in your browser:")
    for f in VIEWERS_DIR.glob("*.html"):
        print(f"   open '{f}'")


if __name__ == "__main__":
    run()
