import sys
import zipfile
import tempfile
import shutil
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).parent))
from db import get_cursor

BASE = Path.home() / "canine-biomechanics"
TEMP_DIR = BASE / "data" / "exports" / "lidar_temp"


def assess_point_cloud(ply_path: Path) -> dict:
    try:
        pcd = o3d.io.read_point_cloud(str(ply_path))
        points = np.asarray(pcd.points)
        if len(points) == 0:
            return {"point_count": 0, "density": 0, "bbox_ok": False, "noise": 999}

        point_count = len(points)

        # Bounding box
        bbox = pcd.get_axis_aligned_bounding_box()
        extent = bbox.get_extent()

        # Check if dimensions are plausible for a Golden Retriever
        # Expected roughly: length 80-120cm, height 50-70cm, width 25-45cm
        dims = sorted(extent)
        bbox_ok = (
            0.2 < dims[0] < 0.6 and
            0.4 < dims[1] < 0.9 and
            0.6 < dims[2] < 1.5
        )

        # Noise estimate via nearest neighbor distances
        pcd_down = pcd.voxel_down_sample(voxel_size=0.02)
        if len(np.asarray(pcd_down.points)) > 10:
            dists = pcd_down.compute_nearest_neighbor_distance()
            noise = float(np.mean(dists))
        else:
            noise = 999

        return {
            "point_count": point_count,
            "density": round(point_count / max(1, float(np.prod(extent))), 1),
            "bbox_ok": bbox_ok,
            "bbox_dims": [round(float(e), 2) for e in extent],
            "noise": round(noise, 4)
        }
    except Exception as e:
        return {"point_count": 0, "density": 0, "bbox_ok": False, "noise": 999, "error": str(e)}


def assess_session(session_id: int, session_name: str, zip_path: str) -> dict:
    print(f"  📡 Assessing: {session_name}")
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    session_temp = TEMP_DIR / session_name

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            ply_files = sorted([f for f in zf.namelist() if f.endswith('.ply')])
            total_frames = len(ply_files)

            if total_frames == 0:
                print(f"    ❌ No PLY files in zip")
                return {"score": 0, "rating": "unusable"}

            # Sample every 10th frame
            sample_indices = list(range(0, total_frames, max(1, total_frames // 10)))
            sample_indices = sample_indices[:10]

            frame_results = []
            subject_detected = 0

            for idx in sample_indices:
                ply_name = ply_files[idx]
                extract_path = session_temp / f"frame_{idx:04d}.ply"
                extract_path.parent.mkdir(parents=True, exist_ok=True)

                with zf.open(ply_name) as src, open(extract_path, 'wb') as dst:
                    dst.write(src.read())

                result = assess_point_cloud(extract_path)
                frame_results.append(result)
                if result.get("bbox_ok"):
                    subject_detected += 1

            # Compute scores
            avg_points = np.mean([r["point_count"] for r in frame_results])
            avg_noise = np.mean([r["noise"] for r in frame_results if r["noise"] < 999])
            subject_ratio = subject_detected / len(sample_indices)
            duration = round(total_frames / 30, 2)

            # Score components
            density_score = min(100, avg_points / 100)
            noise_score = max(0, 100 - avg_noise * 1000)
            subject_score = subject_ratio * 100
            duration_score = min(100, duration * 20)  # 5s = 100

            combined = round(
                density_score * 0.3 +
                noise_score * 0.2 +
                subject_score * 0.3 +
                duration_score * 0.2,
                1
            )

            if combined >= 75:
                rating = "excellent"
            elif combined >= 50:
                rating = "good"
            elif combined >= 25:
                rating = "marginal"
            else:
                rating = "unusable"

            print(f"    Frames: {total_frames} | Duration: {duration}s | Avg points: {int(avg_points)} | Subject: {int(subject_ratio*100)}% | Score: {combined}/100 — {rating}")

            # Store score
            with get_cursor() as c:
                c.execute("""
                    INSERT INTO reliability_scores
                    (file_id, file_type, filename, algorithmic_score, gpt4o_score, 
                     combined_score, usability_rating, recommendations)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, (
                    session_id, "lidar", session_name,
                    combined, None, combined, rating,
                    f"Subject detected in {int(subject_ratio*100)}% of sampled frames. Duration: {duration}s."
                ))

            return {"score": combined, "rating": rating, "frames": total_frames, "duration": duration}

    except Exception as e:
        print(f"    ❌ Error: {e}")
        return {"score": 0, "rating": "unusable", "error": str(e)}
    finally:
        if session_temp.exists():
            shutil.rmtree(session_temp, ignore_errors=True)


def run():
    print("\n📡 LIDAR QUALITY ASSESSMENT")
    print("="*60)

    with get_cursor() as c:
        c.execute("""
            SELECT s.id, s.session_name, s.zip_path
            FROM lidar_sessions s
            LEFT JOIN reliability_scores r ON r.file_id = s.id AND r.file_type = 'lidar'
            WHERE r.id IS NULL
            ORDER BY s.session_name
        """)
        unscored = c.fetchall()

    if not unscored:
        print("  All LiDAR sessions already assessed.")
        return

    print(f"  Assessing {len(unscored)} sessions...\n")

    for row in unscored:
        assess_session(row["id"], row["session_name"], row["zip_path"])

    print("\n✅ LiDAR assessment complete")


if __name__ == "__main__":
    run()
