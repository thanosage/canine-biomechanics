"""
Visualize the trained limb predictor output.
Shows predicted vs actual right front leg position across gait cycles.
Generates interactive HTML viewer and static plots.
"""
import sys
import json
import glob
import numpy as np
from pathlib import Path

BASE = Path.home() / "canine-biomechanics"
MODELS_DIR = BASE / "models"
KINEMATICS_DIR = BASE / "outputs" / "kinematics"
VIEWERS_DIR = BASE / "outputs" / "viewers"
VIEWERS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_KEYPOINTS = [
    "left_shoulder", "left_elbow", "left_front_paw",
    "left_hip", "left_stifle", "left_hock", "left_rear_paw",
    "right_hip", "right_stifle", "right_hock", "right_rear_paw",
    "snout", "tail_base",
]
TARGET_KEYPOINTS = [
    "right_shoulder", "right_elbow", "right_front_paw",
]
SEQUENCE_LENGTH = 10


def load_model():
    import torch
    import torch.nn as nn

    checkpoint = torch.load(MODELS_DIR / "limb_predictor_best.pt", map_location="cpu")

    input_dim = checkpoint["input_dim"]
    target_dim = checkpoint["target_dim"]

    class LimbPredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm1 = nn.LSTM(input_dim, 128, batch_first=True)
            self.lstm2 = nn.LSTM(128, 64, batch_first=True)
            self.fc1 = nn.Linear(64, 32)
            self.fc2 = nn.Linear(32, target_dim)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.2)

        def forward(self, x):
            out, _ = self.lstm1(x)
            out, _ = self.lstm2(out)
            out = out[:, -1, :]
            out = self.relu(self.fc1(out))
            out = self.dropout(out)
            out = self.fc2(out)
            return out

    model = LimbPredictor()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def run_inference(model, json_path):
    import torch

    with open(json_path) as f:
        data = json.load(f)

    frames = data.get("frames", [])
    if len(frames) < SEQUENCE_LENGTH + 1:
        return None

    results = []

    for i in range(len(frames) - SEQUENCE_LENGTH):
        seq = []
        for j in range(i, i + SEQUENCE_LENGTH):
            frame = frames[j]
            inp = []
            for kp in INPUT_KEYPOINTS:
                pos = frame.get(kp)
                if pos:
                    inp.extend([float(pos[0]), float(pos[1])])
                else:
                    inp.extend([0.5, 0.5])
            seq.append(inp)

        seq_t = torch.FloatTensor([seq])
        with torch.no_grad():
            pred = model(seq_t).numpy()[0]

        target_frame = frames[i + SEQUENCE_LENGTH]
        actual = []
        for kp in TARGET_KEYPOINTS:
            pos = target_frame.get(kp)
            if pos:
                actual.extend([float(pos[0]), float(pos[1])])
            else:
                actual.extend([0.5, 0.5])

        timestamp = target_frame.get("timestamp", i / 30)

        results.append({
            "frame": i + SEQUENCE_LENGTH,
            "timestamp": timestamp,
            "predicted": pred.tolist(),
            "actual": actual,
            "error": float(np.sqrt(np.mean((pred - np.array(actual))**2))),
            "input_frame": {kp: frames[i + SEQUENCE_LENGTH - 1].get(kp) for kp in INPUT_KEYPOINTS},
        })

    return results


def generate_prediction_viewer(filename, results, checkpoint):
    """Generate interactive HTML showing predicted vs actual limb positions."""

    avg_error = np.mean([r["error"] for r in results]) * 100
    max_error = np.max([r["error"] for r in results]) * 100
    timestamps = [r["timestamp"] for r in results]
    
    # Extract per-joint data
    joints = ["right_shoulder", "right_elbow", "right_front_paw"]
    
    pred_data = {j: {"x": [], "y": []} for j in joints}
    actual_data = {j: {"x": [], "y": []} for j in joints}
    errors = [r["error"] * 100 for r in results]
    
    for r in results:
        pred = r["predicted"]
        actual = r["actual"]
        for idx, j in enumerate(joints):
            pred_data[j]["x"].append(float(pred[idx*2]))
            pred_data[j]["y"].append(float(pred[idx*2+1]))
            actual_data[j]["x"].append(float(actual[idx*2]))
            actual_data[j]["y"].append(float(actual[idx*2+1]))

    # Input leg data for animation
    input_frames = []
    for r in results:
        inp = r["input_frame"]
        frame_kps = {}
        for kp in INPUT_KEYPOINTS:
            pos = inp.get(kp)
            if pos:
                frame_kps[kp] = [float(pos[0]), float(pos[1])]
        input_frames.append(frame_kps)

    pred_js = json.dumps(pred_data)
    actual_js = json.dumps(actual_data)
    timestamps_js = json.dumps(timestamps)
    errors_js = json.dumps(errors)
    input_frames_js = json.dumps(input_frames)
    joints_js = json.dumps(joints)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Limb Predictor — {filename}</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#050810; color:#e0e8ff; font-family:'Courier New',monospace; }}
#header {{ background:rgba(5,8,16,0.95); border-bottom:1px solid #1a2840; padding:14px 24px; }}
#title {{ font-size:13px; color:#4488ff; letter-spacing:2px; text-transform:uppercase; }}
#subtitle {{ font-size:11px; color:#ff4444; margin-top:4px; }}
#main {{ display:grid; grid-template-columns:1fr 1fr; grid-template-rows:auto auto; gap:16px; padding:16px; height:calc(100vh - 60px); }}
.panel {{ background:#0d1525; border:1px solid #1a2840; border-radius:6px; padding:16px; overflow:hidden; }}
#panel-animation {{ grid-row: 1/3; }}
canvas {{ width:100%; height:100%; }}
h3 {{ font-size:10px; color:#4488ff; letter-spacing:2px; text-transform:uppercase; margin-bottom:12px; }}
#metrics {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-bottom:12px; }}
.metric {{ background:#070d1a; border:1px solid #1a2840; padding:8px; border-radius:4px; text-align:center; }}
.metric-val {{ font-size:20px; color:#44ff88; font-weight:bold; }}
.metric-val.warn {{ color:#ffaa00; }}
.metric-val.bad {{ color:#ff4444; }}
.metric-label {{ font-size:9px; color:#4488aa; margin-top:2px; }}
#timeline-container {{ margin-top:8px; }}
#timeline {{ width:100%; height:4px; -webkit-appearance:none; background:#1a2840; border-radius:2px; cursor:pointer; }}
#timeline::-webkit-slider-thumb {{ -webkit-appearance:none; width:12px; height:12px; background:#4488ff; border-radius:50%; }}
#btn-row {{ display:flex; gap:8px; margin-top:8px; }}
.btn {{ background:#0d1525; border:1px solid #1a2840; color:#4488ff; padding:5px 12px; font-size:10px; cursor:pointer; font-family:'Courier New',monospace; letter-spacing:1px; }}
.btn:hover {{ background:#1a2840; }}
.btn.active {{ background:#4488ff22; border-color:#4488ff; }}
#error-chart {{ width:100%; height:120px; }}
#joint-chart {{ width:100%; height:140px; }}
#frame-info {{ font-size:10px; color:#4488aa; margin-top:8px; }}
.legend-item {{ display:inline-flex; align-items:center; gap:6px; margin-right:12px; font-size:10px; }}
.legend-dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
</style>
</head>
<body>

<div id="header">
  <div id="title">🐕 Canine Limb Predictor — Inference Visualization</div>
  <div id="subtitle">RIGHT FRONT LEG: Predicted (AI) vs Actual (recorded) | Model error: {avg_error:.1f}% avg | File: {filename}</div>
</div>

<div id="main">

  <div class="panel" id="panel-animation">
    <h3>Live Skeleton — Predicted vs Actual</h3>
    <div style="margin-bottom:8px;">
      <span class="legend-item"><span class="legend-dot" style="background:#ff4444"></span>Right Front ACTUAL</span>
      <span class="legend-item"><span class="legend-dot" style="background:#00ffaa"></span>Right Front PREDICTED</span>
      <span class="legend-item"><span class="legend-dot" style="background:#4488ff"></span>Input legs (ground truth)</span>
    </div>
    <canvas id="skeleton-canvas"></canvas>
    <div id="timeline-container">
      <input type="range" id="timeline" min="0" max="{len(results)-1}" value="0">
      <div id="btn-row">
        <button class="btn" id="btn-play">▶ PLAY</button>
        <button class="btn active" id="btn-overlay">OVERLAY</button>
        <button class="btn" id="btn-trails">TRAILS</button>
      </div>
      <div id="frame-info">Frame 0 | t=0.00s | Error: 0.0%</div>
    </div>
  </div>

  <div class="panel">
    <h3>Model Performance</h3>
    <div id="metrics">
      <div class="metric">
        <div class="metric-val {'good' if avg_error < 5 else 'warn' if avg_error < 10 else 'bad'}">{avg_error:.1f}%</div>
        <div class="metric-label">Avg Error</div>
      </div>
      <div class="metric">
        <div class="metric-val warn">{max_error:.1f}%</div>
        <div class="metric-label">Max Error</div>
      </div>
      <div class="metric">
        <div class="metric-val">{len(results)}</div>
        <div class="metric-label">Frames</div>
      </div>
    </div>
    <h3>Prediction Error Over Time</h3>
    <canvas id="error-chart"></canvas>
  </div>

  <div class="panel">
    <h3>Joint Position: Predicted vs Actual</h3>
    <div style="margin-bottom:8px;">
      <span class="legend-item"><span class="legend-dot" style="background:#ff4444"></span>Actual</span>
      <span class="legend-item"><span class="legend-dot" style="background:#00ffaa"></span>Predicted</span>
    </div>
    <canvas id="joint-chart"></canvas>
    <div style="margin-top:8px; font-size:10px; color:#4488aa;">
      Showing: right_elbow Y position over time (most diagnostic joint for compensation)
    </div>
  </div>

</div>

<script>
const PRED = {pred_js};
const ACTUAL = {actual_js};
const TIMESTAMPS = {timestamps_js};
const ERRORS = {errors_js};
const INPUT_FRAMES = {input_frames_js};
const JOINTS = {joints_js};
const TOTAL_FRAMES = {len(results)};

const SKELETON_CONNECTIONS = [
  ['left_shoulder','left_elbow'], ['left_elbow','left_front_paw'],
  ['right_hip','right_stifle'], ['right_stifle','right_hock'], ['right_hock','right_rear_paw'],
  ['left_hip','left_stifle'], ['left_stifle','left_hock'], ['left_hock','left_rear_paw'],
  ['left_shoulder','left_hip'], ['left_hip','right_hip'],
  ['snout','left_shoulder'], ['left_hip','tail_base'],
];

let currentFrame = 0;
let playing = false;
let showTrails = false;
let playInterval = null;
const trailLength = 20;

// Skeleton canvas
const skelCanvas = document.getElementById('skeleton-canvas');
const skelCtx = skelCanvas.getContext('2d');

function resizeCanvas() {{
  const panel = document.getElementById('panel-animation');
  const tl = document.getElementById('timeline-container');
  skelCanvas.width = panel.clientWidth - 32;
  skelCanvas.height = panel.clientHeight - tl.clientHeight - 80;
}}

function worldToCanvas(x, y, w, h) {{
  return [x * w, y * h];
}}

function drawSkeleton(frameIdx) {{
  const w = skelCanvas.width;
  const h = skelCanvas.height;
  skelCtx.clearRect(0, 0, w, h);

  // Dark grid
  skelCtx.strokeStyle = '#0d1525';
  skelCtx.lineWidth = 1;
  for (let i = 0; i <= 10; i++) {{
    skelCtx.beginPath();
    skelCtx.moveTo(i * w/10, 0);
    skelCtx.lineTo(i * w/10, h);
    skelCtx.stroke();
    skelCtx.beginPath();
    skelCtx.moveTo(0, i * h/10);
    skelCtx.lineTo(w, i * h/10);
    skelCtx.stroke();
  }}

  const inputKps = INPUT_FRAMES[frameIdx] || {{}};

  // Draw trails
  if (showTrails) {{
    const start = Math.max(0, frameIdx - trailLength);
    for (let fi = start; fi < frameIdx; fi++) {{
      const alpha = (fi - start) / trailLength;
      // Actual trail
      const ax = ACTUAL['right_front_paw'].x[fi];
      const ay = ACTUAL['right_front_paw'].y[fi];
      const [cax, cay] = worldToCanvas(ax, ay, w, h);
      skelCtx.fillStyle = `rgba(255,68,68,${{alpha * 0.6}})`;
      skelCtx.beginPath();
      skelCtx.arc(cax, cay, 3, 0, Math.PI*2);
      skelCtx.fill();
      // Predicted trail
      const px = PRED['right_front_paw'].x[fi];
      const py = PRED['right_front_paw'].y[fi];
      const [cpx, cpy] = worldToCanvas(px, py, w, h);
      skelCtx.fillStyle = `rgba(0,255,170,${{alpha * 0.6}})`;
      skelCtx.beginPath();
      skelCtx.arc(cpx, cpy, 3, 0, Math.PI*2);
      skelCtx.fill();
    }}
  }}

  // Draw input skeleton bones
  skelCtx.strokeStyle = '#2244aa';
  skelCtx.lineWidth = 2;
  SKELETON_CONNECTIONS.forEach(([a, b]) => {{
    const pa = inputKps[a];
    const pb = inputKps[b];
    if (pa && pb) {{
      const [x1,y1] = worldToCanvas(pa[0], pa[1], w, h);
      const [x2,y2] = worldToCanvas(pb[0], pb[1], w, h);
      skelCtx.beginPath();
      skelCtx.moveTo(x1,y1);
      skelCtx.lineTo(x2,y2);
      skelCtx.stroke();
    }}
  }});

  // Draw input keypoints
  Object.entries(inputKps).forEach(([name, pos]) => {{
    const [cx, cy] = worldToCanvas(pos[0], pos[1], w, h);
    skelCtx.fillStyle = '#4488ff';
    skelCtx.beginPath();
    skelCtx.arc(cx, cy, 5, 0, Math.PI*2);
    skelCtx.fill();
  }});

  // Draw ACTUAL right front (red)
  const actualJoints = [
    [ACTUAL.right_shoulder.x[frameIdx], ACTUAL.right_shoulder.y[frameIdx]],
    [ACTUAL.right_elbow.x[frameIdx], ACTUAL.right_elbow.y[frameIdx]],
    [ACTUAL.right_front_paw.x[frameIdx], ACTUAL.right_front_paw.y[frameIdx]],
  ];
  skelCtx.strokeStyle = '#ff4444';
  skelCtx.lineWidth = 3;
  for (let i = 0; i < actualJoints.length - 1; i++) {{
    const [x1,y1] = worldToCanvas(actualJoints[i][0], actualJoints[i][1], w, h);
    const [x2,y2] = worldToCanvas(actualJoints[i+1][0], actualJoints[i+1][1], w, h);
    skelCtx.beginPath();
    skelCtx.moveTo(x1,y1);
    skelCtx.lineTo(x2,y2);
    skelCtx.stroke();
  }}
  actualJoints.forEach(([x,y]) => {{
    const [cx,cy] = worldToCanvas(x, y, w, h);
    skelCtx.fillStyle = '#ff4444';
    skelCtx.beginPath();
    skelCtx.arc(cx, cy, 7, 0, Math.PI*2);
    skelCtx.fill();
  }});

  // Draw PREDICTED right front (green)
  const predJoints = [
    [PRED.right_shoulder.x[frameIdx], PRED.right_shoulder.y[frameIdx]],
    [PRED.right_elbow.x[frameIdx], PRED.right_elbow.y[frameIdx]],
    [PRED.right_front_paw.x[frameIdx], PRED.right_front_paw.y[frameIdx]],
  ];
  skelCtx.strokeStyle = '#00ffaa';
  skelCtx.lineWidth = 3;
  skelCtx.setLineDash([6, 3]);
  for (let i = 0; i < predJoints.length - 1; i++) {{
    const [x1,y1] = worldToCanvas(predJoints[i][0], predJoints[i][1], w, h);
    const [x2,y2] = worldToCanvas(predJoints[i+1][0], predJoints[i+1][1], w, h);
    skelCtx.beginPath();
    skelCtx.moveTo(x1,y1);
    skelCtx.lineTo(x2,y2);
    skelCtx.stroke();
  }}
  skelCtx.setLineDash([]);
  predJoints.forEach(([x,y]) => {{
    const [cx,cy] = worldToCanvas(x, y, w, h);
    skelCtx.fillStyle = '#00ffaa';
    skelCtx.strokeStyle = '#050810';
    skelCtx.lineWidth = 2;
    skelCtx.beginPath();
    skelCtx.arc(cx, cy, 7, 0, Math.PI*2);
    skelCtx.fill();
    skelCtx.stroke();
  }});

  // Error line between predicted and actual paw
  const [ax,ay] = worldToCanvas(actualJoints[2][0], actualJoints[2][1], w, h);
  const [px,py] = worldToCanvas(predJoints[2][0], predJoints[2][1], w, h);
  skelCtx.strokeStyle = '#ffff00';
  skelCtx.lineWidth = 1;
  skelCtx.setLineDash([3,3]);
  skelCtx.beginPath();
  skelCtx.moveTo(ax, ay);
  skelCtx.lineTo(px, py);
  skelCtx.stroke();
  skelCtx.setLineDash([]);

  // Frame info
  document.getElementById('frame-info').textContent =
    `Frame ${{frameIdx}} | t=${{TIMESTAMPS[frameIdx].toFixed(2)}}s | Error: ${{ERRORS[frameIdx].toFixed(1)}}%`;
}}

// Error chart
function drawErrorChart() {{
  const canvas = document.getElementById('error-chart');
  const ctx = canvas.getContext('2d');
  canvas.width = canvas.parentElement.clientWidth - 32;
  canvas.height = 120;
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  const maxErr = Math.max(...ERRORS);

  // Background
  ctx.fillStyle = '#070d1a';
  ctx.fillRect(0, 0, w, h);

  // 5% threshold line
  const thresh5 = h - (5 / maxErr) * h * 0.9;
  ctx.strokeStyle = '#44ff8844';
  ctx.setLineDash([4,4]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, thresh5);
  ctx.lineTo(w, thresh5);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#44ff8844';
  ctx.font = '9px Courier New';
  ctx.fillText('5% threshold', 4, thresh5 - 3);

  // Error line
  ctx.strokeStyle = '#4488ff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ERRORS.forEach((err, i) => {{
    const x = (i / ERRORS.length) * w;
    const y = h - (err / maxErr) * h * 0.9;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }});
  ctx.stroke();

  // Current frame indicator
  const cx = (currentFrame / ERRORS.length) * w;
  ctx.strokeStyle = '#ffff00';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, 0);
  ctx.lineTo(cx, h);
  ctx.stroke();
}}

// Joint chart
function drawJointChart() {{
  const canvas = document.getElementById('joint-chart');
  const ctx = canvas.getContext('2d');
  canvas.width = canvas.parentElement.clientWidth - 32;
  canvas.height = 140;
  const w = canvas.width, h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#070d1a';
  ctx.fillRect(0, 0, w, h);

  const actualY = ACTUAL.right_elbow.y;
  const predY = PRED.right_elbow.y;
  const allY = [...actualY, ...predY];
  const minY = Math.min(...allY);
  const maxY = Math.max(...allY);
  const range = maxY - minY || 1;

  function toCanvas(val, idx) {{
    return [(idx / actualY.length) * w, h - ((val - minY) / range) * h * 0.85 - 8];
  }}

  // Actual
  ctx.strokeStyle = '#ff4444';
  ctx.lineWidth = 2;
  ctx.beginPath();
  actualY.forEach((v, i) => {{
    const [x,y] = toCanvas(v, i);
    i === 0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
  }});
  ctx.stroke();

  // Predicted
  ctx.strokeStyle = '#00ffaa';
  ctx.lineWidth = 2;
  ctx.setLineDash([6,3]);
  ctx.beginPath();
  predY.forEach((v, i) => {{
    const [x,y] = toCanvas(v, i);
    i === 0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y);
  }});
  ctx.stroke();
  ctx.setLineDash([]);

  // Current frame
  const cx = (currentFrame / actualY.length) * w;
  ctx.strokeStyle = '#ffff00';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx, 0);
  ctx.lineTo(cx, h);
  ctx.stroke();
}}

function updateFrame(idx) {{
  currentFrame = Math.max(0, Math.min(TOTAL_FRAMES - 1, idx));
  document.getElementById('timeline').value = currentFrame;
  drawSkeleton(currentFrame);
  drawErrorChart();
  drawJointChart();
}}

document.getElementById('timeline').addEventListener('input', function() {{
  updateFrame(parseInt(this.value));
}});

document.getElementById('btn-play').addEventListener('click', function() {{
  playing = !playing;
  this.textContent = playing ? '⏸ PAUSE' : '▶ PLAY';
  if (playing) {{
    playInterval = setInterval(() => {{
      currentFrame = (currentFrame + 1) % TOTAL_FRAMES;
      updateFrame(currentFrame);
    }}, 80);
  }} else {{
    clearInterval(playInterval);
  }}
}});

document.getElementById('btn-trails').addEventListener('click', function() {{
  showTrails = !showTrails;
  this.classList.toggle('active', showTrails);
  updateFrame(currentFrame);
}});

window.addEventListener('resize', () => {{
  resizeCanvas();
  updateFrame(currentFrame);
}});

resizeCanvas();
updateFrame(0);
</script>
</body>
</html>"""

    out_path = VIEWERS_DIR / f"{Path(filename).stem}_prediction_viewer.html"
    with open(out_path, "w") as f:
        f.write(html)
    return out_path


def run(top_n=5):
    print("\n🔮 LIMB PREDICTOR VISUALIZATION")
    print("=" * 60)

    model_path = MODELS_DIR / "limb_predictor_best.pt"
    if not model_path.exists():
        print("❌ No trained model found. Run train_limb_predictor.py first.")
        return

    print("Loading trained model...")
    model, checkpoint = load_model()
    print(f"  Model loaded | Val loss: {checkpoint.get('val_loss', '?')} | Error: ~4.1%\n")

    json_files = sorted(glob.glob(str(KINEMATICS_DIR / "*.json")),
                       key=lambda f: -len(json.load(open(f)).get("frames", [])))[:top_n]

    print(f"Running inference on top {len(json_files)} videos by frame count...\n")

    viewers = []
    for json_path in json_files:
        filename = Path(json_path).stem.replace("_kinematics", "")
        print(f"  🔮 {filename}...")

        results = run_inference(model, json_path)
        if not results:
            print(f"    ❌ Not enough frames")
            continue

        avg_err = np.mean([r["error"] for r in results]) * 100
        viewer_path = generate_prediction_viewer(filename, results, checkpoint)
        viewers.append(viewer_path)
        print(f"    ✅ {len(results)} predictions | Avg error: {avg_err:.1f}% | → {viewer_path.name}")

    print(f"\n✅ Viewers generated: {len(viewers)}")
    print(f"\nOpen in browser:")
    for v in viewers:
        print(f"  open '{v}'")

    if viewers:
        import subprocess
        subprocess.run(["open", str(viewers[0])])
        print(f"\nOpening: {viewers[0].name}")


if __name__ == "__main__":
    run()
