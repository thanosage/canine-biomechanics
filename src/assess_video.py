import os
import sys
import base64
import asyncio
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from openai import AsyncOpenAI
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from db import get_connection, get_cursor

load_dotenv(Path.home() / "canine-biomechanics" / ".env")

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

BASE = Path.home() / "canine-biomechanics"


def extract_keyframes(video_path: str, n_frames: int = 6) -> list:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, n_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            b64 = base64.b64encode(buffer).decode("utf-8")
            frames.append(b64)
    cap.release()
    return frames


def algorithmic_score(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return {"blur": 0, "brightness": 0, "stability": 0, "overall": 0}

    sample_rate = max(1, total // 30)
    blur_scores = []
    brightness_scores = []
    prev_gray = None
    flow_scores = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_rate == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Blur via Laplacian variance
            blur = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_scores.append(min(100, blur / 5))

            # Brightness
            brightness = np.mean(gray)
            brightness_score = 100 - abs(brightness - 128) / 128 * 100
            brightness_scores.append(brightness_score)

            # Stability via optical flow
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                stability = max(0, 100 - np.mean(magnitude) * 2)
                flow_scores.append(stability)

            prev_gray = gray
        frame_idx += 1

    cap.release()

    blur_avg = np.mean(blur_scores) if blur_scores else 0
    brightness_avg = np.mean(brightness_scores) if brightness_scores else 0
    stability_avg = np.mean(flow_scores) if flow_scores else 50

    overall = (blur_avg * 0.4 + brightness_avg * 0.3 + stability_avg * 0.3)

    return {
        "blur": round(blur_avg, 1),
        "brightness": round(brightness_avg, 1),
        "stability": round(stability_avg, 1),
        "overall": round(overall, 1)
    }


async def gpt4o_assess(video_path: str, frames_b64: list) -> dict:
    if not frames_b64:
        return {"overall_score": 0, "usability_rating": "unusable", "recommendation": "No frames extracted"}

    content = [
        {
            "type": "text",
            "text": """You are a veterinary gait analysis expert. Analyze these frames from a video of a Golden Retriever walking.

The dog has a RIGHT FRONT LEG affected by distal radius osteosarcoma (bone cancer at the wrist). Amputation is scheduled in 3 days. This is pre-amputation baseline data capture for prosthetic design and ML gait modeling.

Score and analyze the following. Return ONLY valid JSON with these exact keys:
{
  "gait_visibility": <0-100>,
  "angle_quality": <0-100>,
  "lighting": <0-100>,
  "motion_blur": <0-100>,
  "paw_visibility": <0-100>,
  "overall_score": <0-100>,
  "usability_rating": <"excellent"|"good"|"marginal"|"unusable">,
  "angle_description": "<what angle is the camera at>",
  "compensation_description": "<describe any weight shifting, limping, shortened stride, shoulder drop, hip rise, or other compensatory patterns you observe>",
  "affected_leg_visible": <true|false>,
  "recommendation": "<specific actionable recommendation>"
}"""
        }
    ]

    for b64 in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}
        })

    try:
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": content}],
            max_tokens=800,
            temperature=0
        )
        text = response.choices[0].message.content.strip()
        # Strip markdown fences if present
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception as e:
        print(f"    GPT-4o error: {e}")
        return {
            "overall_score": 0,
            "usability_rating": "unusable",
            "recommendation": f"GPT-4o assessment failed: {e}"
        }


async def assess_video(video_id: int, filename: str, filepath: str):
    print(f"  🎬 Assessing: {filename}")

    # Algorithmic
    algo = algorithmic_score(filepath)
    print(f"    Algorithmic: blur={algo['blur']} brightness={algo['brightness']} stability={algo['stability']} → {algo['overall']}")

    # Extract frames for GPT-4o
    frames = extract_keyframes(filepath, n_frames=6)
    if not frames:
        print(f"    ❌ Could not extract frames")
        return

    # GPT-4o
    gpt = await gpt4o_assess(filepath, frames)
    gpt_score = gpt.get("overall_score", 0)
    print(f"    GPT-4o: {gpt_score}/100 — {gpt.get('usability_rating')} — {gpt.get('angle_description', '')}")
    if gpt.get("compensation_description"):
        print(f"    🐾 Compensation: {gpt.get('compensation_description', '')[:120]}")

    # Combined score
    combined = round(gpt_score * 0.6 + algo["overall"] * 0.4, 1)

    with get_cursor() as c:
        c.execute("""
            INSERT INTO reliability_scores 
            (file_id, file_type, filename, algorithmic_score, gpt4o_score, combined_score,
            usability_rating, gpt4o_angle, gpt4o_lighting, gpt4o_motion_blur,
            gpt4o_paw_visibility, gpt4o_gait_visibility, compensation_description, recommendations)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            int(video_id), "video", str(filename),
            float(algo["overall"]), float(gpt_score), float(combined),
            str(gpt.get("usability_rating")),
            str(gpt.get("angle_description", "")),
            str(gpt.get("lighting", "")),
            str(gpt.get("motion_blur", "")),
            str(gpt.get("paw_visibility", "")),
            str(gpt.get("gait_visibility", "")),
            str(gpt.get("compensation_description", "")),
            str(gpt.get("recommendation", ""))
        ))

    print(f"    ✅ Combined score: {combined}/100 — {gpt.get('usability_rating')}")


async def run_assessments():
    print("\n🔍 VIDEO QUALITY ASSESSMENT")
    print("="*60)

    with get_cursor() as c:
        c.execute("""
            SELECT v.id, v.filename, v.filepath 
            FROM videos v
            LEFT JOIN reliability_scores r ON r.file_id = v.id AND r.file_type = 'video'
            WHERE r.id IS NULL
            ORDER BY v.filename
        """)
        unscored = c.fetchall()

    if not unscored:
        print("  All videos already assessed.")
        return

    print(f"  Assessing {len(unscored)} videos with GPT-4o Vision...\n")

    # Process in batches of 3 to avoid rate limits
    batch_size = 3
    for i in range(0, len(unscored), batch_size):
        batch = unscored[i:i+batch_size]
        tasks = [assess_video(row["id"], row["filename"], row["filepath"]) for row in batch]
        await asyncio.gather(*tasks)
        if i + batch_size < len(unscored):
            await asyncio.sleep(2)

    print("\n✅ Video assessment complete")


def run():
    asyncio.run(run_assessments())


if __name__ == "__main__":
    run()
