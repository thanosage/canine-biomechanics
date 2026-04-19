import os
import sys
import hashlib
import zipfile
import subprocess
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import open3d as o3d
import psycopg2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from db import get_connection, get_cursor, init_db

BASE = Path.home() / "canine-biomechanics"
VIDEOS_DIR = BASE / "data" / "videos"
LIDAR_DIR = BASE / "data" / "lidar"
FOOTPRINTS_DIR = BASE / "data" / "footprints"

VIDEO_EXTENSIONS = {".mov", ".mp4", ".MOV", ".MP4", ".HEIC", ".heic"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".PNG"}


def hash_file(filepath: Path) -> str:
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            md5.update(chunk)
    return md5.hexdigest()


def get_video_metadata(filepath: Path) -> dict:
    cap = cv2.VideoCapture(str(filepath))
    if not cap.isOpened():
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    cap.release()
    return {
        "fps": round(fps, 2),
        "frame_count": int(frame_count),
        "resolution_w": w,
        "resolution_h": h,
        "duration_seconds": round(duration, 2)
    }


def get_ply_point_count(ply_path: Path) -> int:
    try:
        pcd = o3d.io.read_point_cloud(str(ply_path))
        return len(pcd.points)
    except Exception:
        return 0


def ingest_videos():
    print("\n📹 Ingesting videos...")
    results = {"new": 0, "duplicate": 0, "error": 0}

    for ext in VIDEO_EXTENSIONS:
        for filepath in VIDEOS_DIR.glob(f"*{ext}"):
            try:
                file_hash = hash_file(filepath)
                file_size_mb = round(filepath.stat().st_size / 1024 / 1024, 2)

                with get_cursor() as c:
                    # Check duplicate by hash
                    c.execute("SELECT id FROM videos WHERE file_hash = %s", (file_hash,))
                    if c.fetchone():
                        print(f"  ⚠️  Duplicate: {filepath.name}")
                        results["duplicate"] += 1
                        continue

                    meta = get_video_metadata(filepath)
                    if not meta:
                        print(f"  ❌ Could not read: {filepath.name}")
                        results["error"] += 1
                        continue

                    c.execute("""
                        INSERT INTO videos 
                        (filename, filepath, file_hash, duration_seconds, resolution_w, 
                         resolution_h, fps, file_size_mb, status)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'new')
                        ON CONFLICT (filepath) DO NOTHING
                    """, (
                        filepath.name,
                        str(filepath),
                        file_hash,
                        meta.get("duration_seconds"),
                        meta.get("resolution_w"),
                        meta.get("resolution_h"),
                        meta.get("fps"),
                        file_size_mb
                    ))

                print(f"  ✅ {filepath.name} | {meta.get('duration_seconds')}s | {meta.get('resolution_w')}x{meta.get('resolution_h')} | {meta.get('fps')}fps")
                results["new"] += 1

            except Exception as e:
                print(f"  ❌ Error {filepath.name}: {e}")
                results["error"] += 1

    print(f"\n  Videos: {results['new']} new, {results['duplicate']} duplicates, {results['error']} errors")
    return results


def ingest_lidar():
    print("\n📡 Ingesting LiDAR sessions...")
    results = {"new": 0, "duplicate": 0, "error": 0}

    for session_dir in sorted(LIDAR_DIR.iterdir()):
        if not session_dir.is_dir():
            continue

        session_name = session_dir.name
        zip_dir = session_dir / "Zipped_PLY"

        if not zip_dir.exists():
            print(f"  ⚠️  No Zipped_PLY in {session_name}")
            continue

        zips = list(zip_dir.glob("*.zip"))
        if not zips:
            print(f"  ⚠️  No zip file in {session_name}")
            continue

        zip_path = zips[0]

        try:
            file_hash = hash_file(zip_path)
            file_size_mb = round(zip_path.stat().st_size / 1024 / 1024, 2)

            with get_cursor() as c:
                c.execute("SELECT id FROM lidar_sessions WHERE file_hash = %s", (file_hash,))
                if c.fetchone():
                    print(f"  ⚠️  Duplicate: {session_name}")
                    results["duplicate"] += 1
                    continue

            # Count PLY frames in zip
            frame_count = 0
            point_density = 0
            with zipfile.ZipFile(zip_path, 'r') as zf:
                ply_files = [f for f in zf.namelist() if f.endswith('.ply')]
                frame_count = len(ply_files)

                # Sample first PLY for point density
                if ply_files:
                    first_ply = ply_files[0]
                    extract_path = BASE / "data" / "exports" / "temp_sample.ply"
                    extract_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(first_ply) as src, open(extract_path, 'wb') as dst:
                        dst.write(src.read())
                    point_density = get_ply_point_count(extract_path)
                    extract_path.unlink(missing_ok=True)

            # Estimate duration at 30fps
            duration_seconds = round(frame_count / 30, 2)

            with get_cursor() as c:
                c.execute("""
                    INSERT INTO lidar_sessions
                    (session_name, session_path, zip_path, file_hash, frame_count,
                     duration_seconds, point_density, file_size_mb, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'new')
                    ON CONFLICT (session_name) DO NOTHING
                """, (
                    session_name,
                    str(session_dir),
                    str(zip_path),
                    file_hash,
                    frame_count,
                    duration_seconds,
                    point_density,
                    file_size_mb
                ))

            print(f"  ✅ {session_name} | {frame_count} frames | {duration_seconds}s | {point_density} pts/frame")
            results["new"] += 1

        except Exception as e:
            print(f"  ❌ Error {session_name}: {e}")
            results["error"] += 1

    print(f"\n  LiDAR: {results['new']} new, {results['duplicate']} duplicates, {results['error']} errors")
    return results


def ingest_footprints():
    print("\n🐾 Ingesting footprint images...")
    results = {"new": 0, "duplicate": 0, "error": 0}

    for ext in IMAGE_EXTENSIONS:
        for filepath in FOOTPRINTS_DIR.glob(f"*{ext}"):
            try:
                file_hash = hash_file(filepath)
                file_size_mb = round(filepath.stat().st_size / 1024 / 1024, 2)

                with get_cursor() as c:
                    c.execute("SELECT id FROM footprints WHERE file_hash = %s", (file_hash,))
                    if c.fetchone():
                        print(f"  ⚠️  Duplicate: {filepath.name}")
                        results["duplicate"] += 1
                        continue

                    c.execute("""
                        INSERT INTO footprints (filename, filepath, file_hash, file_size_mb)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (filepath) DO NOTHING
                    """, (filepath.name, str(filepath), file_hash, file_size_mb))

                print(f"  ✅ {filepath.name} | {file_size_mb}MB")
                results["new"] += 1

            except Exception as e:
                print(f"  ❌ Error {filepath.name}: {e}")
                results["error"] += 1

    print(f"\n  Footprints: {results['new']} new, {results['duplicate']} duplicates, {results['error']} errors")
    return results


def print_summary():
    print("\n" + "="*60)
    print("📊 CATALOG SUMMARY")
    print("="*60)

    with get_cursor() as c:
        c.execute("SELECT COUNT(*) as cnt, COALESCE(SUM(duration_seconds),0) as dur, COALESCE(SUM(file_size_mb),0) as mb FROM videos")
        row = c.fetchone()
        print(f"  Videos:          {row['cnt']} files | {round(row['dur'],1)}s total | {round(row['mb'],1)}MB")

        c.execute("SELECT COUNT(*) as cnt, COALESCE(SUM(duration_seconds),0) as dur, COALESCE(SUM(file_size_mb),0) as mb FROM lidar_sessions")
        row = c.fetchone()
        print(f"  LiDAR sessions:  {row['cnt']} sessions | {round(row['dur'],1)}s total | {round(row['mb'],1)}MB")

        c.execute("SELECT COUNT(*) as cnt FROM footprints")
        row = c.fetchone()
        print(f"  Footprints:      {row['cnt']} images")

        c.execute("SELECT COUNT(*) as cnt FROM reliability_scores")
        row = c.fetchone()
        print(f"  Scored files:    {row['cnt']}")

    print("="*60)

def run_ingest():
    print("\n🐕 CANINE BIOMECHANICS — INGEST")
    print("="*60)
    init_db()
    ingest_videos()
    ingest_lidar()
    ingest_footprints()
    print_summary()
    print("\n✅ Ingest complete\n")


if __name__ == "__main__":
    run_ingest()
