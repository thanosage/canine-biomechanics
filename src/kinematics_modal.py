"""
Modal GPU-accelerated kinematics processing using DeepLabCut superanimal_quadruped.
Runs real joint detection on cloud H100 GPU, returns precise keypoints to local pipeline.
"""
import sys
import tempfile
from pathlib import Path

import modal

modal.enable_output()

app = modal.App("canine-biomechanics-dlc")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libhdf5-dev",
        "pkg-config",
        "ffmpeg",
        "libavcodec-dev",
        "libavformat-dev",
        "libhdf5-serial-dev",
        "hdf5-tools",
    )
    .run_commands(
        "pip install --upgrade pip setuptools wheel",
        "pip install 'numpy>=2.0.0'",
        "pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121",
        "pip install opencv-python-headless==4.9.0.80",
        "pip install Pillow==10.2.0 pandas==2.0.3",
        "pip install tables==3.9.2",
        "pip install ruamel.yaml filterpy imgaug dlclibrary",
        "pip install deeplabcut[modelzoo]==2.3.11 --no-deps",
        "pip install tensorflow-cpu==2.13.0",
    )
)


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    memory=16384,
)
def process_video_gpu(video_bytes: bytes, filename: str, sample_fps: int = 5) -> dict:
    import os
    import glob
    import traceback
    import numpy as np
    import pandas as pd
    import cv2

    with tempfile.NamedTemporaryFile(suffix='.mov', delete=False, dir='/tmp') as f:
        f.write(video_bytes)
        tmp_path = f.name

    output_dir = f'/tmp/dlc_output_{filename.replace(".", "_")}'
    os.makedirs(output_dir, exist_ok=True)

    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        print(f"[{filename}] {total_frames} frames @ {fps:.1f}fps | {w}x{h}")
        print(f"[{filename}] Running DeepLabCut superanimal_quadruped on H100...")

        import deeplabcut
        deeplabcut.video_inference_superanimal(
            [tmp_path],
            superanimal_name="superanimal_quadruped",
            videotype="mov",
            save_as_csv=True,
            destfolder=output_dir
        )

        csv_files = glob.glob(f'{output_dir}/*.csv')
        if not csv_files:
            raise ValueError("No CSV output from DeepLabCut — inference may have failed silently")

        print(f"[{filename}] Parsing keypoints from CSV...")
        df = pd.read_csv(csv_files[0], header=[1, 2], index_col=0)
        print(f"[{filename}] CSV shape: {df.shape} | Columns: {list(df.columns[:6])}")

        frames_data = parse_dlc_csv(df, fps, w, h, sample_fps)
        print(f"[{filename}] Extracted {len(frames_data)} frames with keypoints")

        metrics = compute_metrics(frames_data)
        print(f"[{filename}] Elbow asymmetry: {metrics.get('elbow_symmetry_index', '?')}%")

        return {
            "filename": filename,
            "total_frames": total_frames,
            "fps": float(fps),
            "width": w,
            "height": h,
            "frames_data": frames_data,
            "metrics": metrics,
            "status": "success",
            "method": "deeplabcut_superanimal_quadruped"
        }

    except Exception as e:
        print(f"[{filename}] ERROR: {e}")
        traceback.print_exc()
        return {"filename": filename, "status": "error", "error": str(e)}

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        try:
            import shutil
            shutil.rmtree(output_dir, ignore_errors=True)
        except Exception:
            pass


def parse_dlc_csv(df, fps, img_w, img_h, sample_fps=5):
    """Parse DeepLabCut superanimal_quadruped CSV into our keypoint format."""
    frames_data = []
    sample_every = max(1, int(fps / sample_fps))

    dlc_to_ours = {
        'nose': 'snout',
        'left_ear': 'left_ear',
        'right_ear': 'right_ear',
        'left_shoulder': 'left_shoulder',
        'right_shoulder': 'right_shoulder',
        'left_elbow': 'left_elbow',
        'right_elbow': 'right_elbow',
        'left_front_paw': 'left_front_paw',
        'right_front_paw': 'right_front_paw',
        'left_hip': 'left_hip',
        'right_hip': 'right_hip',
        'left_knee': 'left_stifle',
        'right_knee': 'right_stifle',
        'left_ankle': 'left_hock',
        'right_ankle': 'right_hock',
        'left_back_paw': 'left_rear_paw',
        'right_back_paw': 'right_rear_paw',
        'tail_base': 'tail_base',
    }

    for frame_idx in range(0, len(df), sample_every):
        if frame_idx >= len(df):
            break

        row = df.iloc[frame_idx]
        kps = {}

        for dlc_name, our_name in dlc_to_ours.items():
            try:
                x = float(row[(dlc_name, 'x')])
                y = float(row[(dlc_name, 'y')])
                likelihood = float(row[(dlc_name, 'likelihood')])
                if likelihood > 0.6 and img_w > 0 and img_h > 0:
                    kps[our_name] = [float(x / img_w), float(y / img_h)]
            except (KeyError, ValueError):
                pass

        kps['frame'] = int(frame_idx)
        kps['timestamp'] = float(frame_idx / fps)
        kps['confidence'] = 1.0
        kps['angles'] = {}
        frames_data.append(kps)

    return frames_data


def compute_metrics(frames_data):
    """Compute gait symmetry and compensation metrics from keypoint sequences."""
    import numpy as np

    def angle_between(p1, p2, p3):
        if any(x is None for x in [p1, p2, p3]):
            return None
        v1 = np.array(p1) - np.array(p2)
        v2 = np.array(p3) - np.array(p2)
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        return float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))

    right_elbows, left_elbows = [], []
    right_shoulders, left_shoulders = [], []
    right_stifles, left_stifles = [], []

    for frame in frames_data:
        re = angle_between(frame.get("right_shoulder"), frame.get("right_elbow"), frame.get("right_front_paw"))
        le = angle_between(frame.get("left_shoulder"), frame.get("left_elbow"), frame.get("left_front_paw"))
        rs = angle_between(frame.get("snout"), frame.get("right_shoulder"), frame.get("right_elbow"))
        ls = angle_between(frame.get("snout"), frame.get("left_shoulder"), frame.get("left_elbow"))
        rst = angle_between(frame.get("right_hip"), frame.get("right_stifle"), frame.get("right_hock"))
        lst = angle_between(frame.get("left_hip"), frame.get("left_stifle"), frame.get("left_hock"))

        if re: right_elbows.append(re)
        if le: left_elbows.append(le)
        if rs: right_shoulders.append(rs)
        if ls: left_shoulders.append(ls)
        if rst: right_stifles.append(rst)
        if lst: left_stifles.append(lst)

        frame["angles"] = {
            "right_elbow_angle": re,
            "left_elbow_angle": le,
            "right_shoulder_angle": rs,
            "left_shoulder_angle": ls,
            "right_stifle_angle": rst,
            "left_stifle_angle": lst,
        }

    metrics = {"total_frames_analyzed": len(frames_data)}

    if right_elbows and left_elbows:
        re_range = max(right_elbows) - min(right_elbows)
        le_range = max(left_elbows) - min(left_elbows)
        metrics["right_elbow_range"] = round(re_range, 1)
        metrics["left_elbow_range"] = round(le_range, 1)
        metrics["elbow_symmetry_index"] = round(abs(re_range - le_range) / max(le_range, 1) * 100, 1)
        metrics["right_elbow_mean"] = round(float(np.mean(right_elbows)), 1)
        metrics["left_elbow_mean"] = round(float(np.mean(left_elbows)), 1)

    if right_shoulders and left_shoulders:
        rs_range = max(right_shoulders) - min(right_shoulders)
        ls_range = max(left_shoulders) - min(left_shoulders)
        metrics["right_shoulder_range"] = round(rs_range, 1)
        metrics["left_shoulder_range"] = round(ls_range, 1)
        metrics["shoulder_symmetry_index"] = round(abs(rs_range - ls_range) / max(ls_range, 1) * 100, 1)

    if right_stifles and left_stifles:
        metrics["right_stifle_range"] = round(max(right_stifles) - min(right_stifles), 1)
        metrics["left_stifle_range"] = round(max(left_stifles) - min(left_stifles), 1)

    return metrics


def run_on_modal(video_files: list = None, sample_fps: int = 5):
    """Run DeepLabCut kinematics on Modal H100 GPU. Saves results and generates 3D viewers."""
    sys.path.insert(0, str(Path(__file__).parent))
    from db import get_cursor
    from kinematics import save_kinematics_json, generate_3d_viewer

    with get_cursor() as c:
        if video_files:
            placeholders = ','.join(['%s'] * len(video_files))
            c.execute(
                f"SELECT id, filename, filepath FROM videos WHERE filename IN ({placeholders})",
                video_files
            )
        else:
            c.execute("""
                SELECT v.id, v.filename, v.filepath
                FROM videos v
                JOIN reliability_scores r ON r.file_id = v.id AND r.file_type = 'video'
                WHERE r.usability_rating IN ('excellent', 'good')
                ORDER BY r.combined_score DESC
                LIMIT 10
            """)
        videos = c.fetchall()

    print(f"\n🚀 MODAL GPU KINEMATICS — DeepLabCut superanimal_quadruped")
    print(f"=" * 60)
    print(f"  Processing {len(videos)} videos on H100 GPU...\n")

    with app.run():
        for row in videos:
            filename = row["filename"]
            filepath = row["filepath"]
            size_mb = Path(filepath).stat().st_size / 1024 / 1024

            print(f"  📤 Uploading: {filename} ({size_mb:.1f}MB)")

            with open(filepath, 'rb') as f:
                video_bytes = f.read()

            print(f"  ⚡ Running DeepLabCut on H100...")
            result = process_video_gpu.remote(video_bytes, filename, sample_fps)

            if result["status"] == "success":
                frames_data = result["frames_data"]
                metrics = result["metrics"]
                method = result.get("method", "unknown")

                json_path = save_kinematics_json(filename, frames_data, metrics)
                viewer_path = generate_3d_viewer(filename, frames_data, metrics)

                asym = metrics.get('elbow_symmetry_index', '?')
                print(f"  ✅ {filename}: {len(frames_data)} frames | Asymmetry: {asym}% | Method: {method}")
                print(f"     → {viewer_path.name}")
            else:
                print(f"  ❌ {filename}: {result.get('error', 'Unknown error')}")

    print(f"\n✅ Complete")
    print(f"   open ~/canine-biomechanics/outputs/viewers/")


if __name__ == "__main__":
    run_on_modal(sample_fps=5)