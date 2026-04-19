import os
import sys
import json
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from db import get_cursor

load_dotenv(Path.home() / "canine-biomechanics" / ".env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def synthesize_compensation_profile() -> str:
    with get_cursor() as c:
        c.execute("""
            SELECT filename, compensation_description, usability_rating, combined_score
            FROM reliability_scores
            WHERE file_type = 'video'
            AND compensation_description IS NOT NULL
            AND compensation_description != ''
            AND usability_rating IN ('excellent', 'good', 'marginal')
            ORDER BY combined_score DESC
        """)
        rows = c.fetchall()

    if not rows:
        return "No compensation data available yet. Run video assessment first."

    observations = "\n".join([
        f"[{row['filename']} | score {row['combined_score']} | {row['usability_rating']}]: {row['compensation_description']}"
        for row in rows
    ])

    prompt = f"""You are a veterinary biomechanics expert specializing in canine gait analysis and prosthetic design.

Below are observations from {len(rows)} video clips of a Golden Retriever with RIGHT FRONT LEG distal radius osteosarcoma. Amputation is scheduled in 3 days. This analysis will inform prosthetic design and ML gait modeling for a post-amputation robotic prosthetic.

OBSERVATIONS:
{observations}

Based on these observations, synthesize a comprehensive clinical gait compensation profile. Include:

1. PRIMARY COMPENSATION STRATEGY — how is she redistributing weight?
2. LOAD DISTRIBUTION — estimated % weight bearing on each limb (RF, LF, RR, LR)
3. GAIT ASYMMETRY — stride length differences, timing differences between limbs
4. MUSCLE GROUPS UNDER STRESS — which muscles are overloaded from compensation
5. JOINT STRESS POINTS — which joints are at risk from abnormal loading
6. NATURAL MOVEMENT PATTERNS — what natural movements remain intact
7. PROSTHETIC DESIGN IMPLICATIONS — what does this compensation pattern mean for a future AI-driven prosthetic? What should the ML model prioritize?
8. THREE-LEGGED ADAPTATION PREDICTION — how will her gait likely change post-amputation?

Be specific, technical, and clinically precise. This data will be shared with veterinary surgeons and robotics researchers."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1500,
        temperature=0.3
    )

    return response.choices[0].message.content


def get_capture_recommendations() -> str:
    with get_cursor() as c:
        c.execute("""
            SELECT 
                COUNT(*) FILTER (WHERE file_type = 'video') as total_videos,
                COUNT(*) FILTER (WHERE file_type = 'video' AND usability_rating = 'excellent') as excellent,
                COUNT(*) FILTER (WHERE file_type = 'video' AND usability_rating = 'good') as good,
                COUNT(*) FILTER (WHERE file_type = 'video' AND usability_rating = 'marginal') as marginal,
                COUNT(*) FILTER (WHERE file_type = 'video' AND usability_rating = 'unusable') as unusable,
                COUNT(*) FILTER (WHERE file_type = 'lidar') as total_lidar,
                AVG(combined_score) FILTER (WHERE file_type = 'video') as avg_video_score,
                AVG(combined_score) FILTER (WHERE file_type = 'lidar') as avg_lidar_score
            FROM reliability_scores
        """)
        stats = c.fetchone()

        c.execute("""
            SELECT gpt4o_angle, COUNT(*) as cnt
            FROM reliability_scores
            WHERE file_type = 'video'
            GROUP BY gpt4o_angle
        """)
        angles = c.fetchall()

    angle_summary = ", ".join([f"{r['gpt4o_angle']}: {r['cnt']}" for r in angles if r['gpt4o_angle']])

    prompt = f"""You are advising a dog owner who has 3 days before their Golden Retriever undergoes front leg amputation. They are capturing pre-amputation gait data for prosthetic design research.

Current dataset:
- Videos: {stats['total_videos']} total | excellent: {stats['excellent']} | good: {stats['good']} | marginal: {stats['marginal']} | unusable: {stats['unusable']}
- Average video quality score: {round(stats['avg_video_score'] or 0, 1)}/100
- LiDAR sessions: {stats['total_lidar']} | Average score: {round(stats['avg_lidar_score'] or 0, 1)}/100
- Camera angles captured: {angle_summary or 'unknown'}
- Footprint data: available

Based on this, give specific, actionable capture recommendations for the remaining time before Tuesday. 
What angles are missing? What should they prioritize? What would most improve the ML training dataset?
Be specific — "capture 3 clips from the right side at shoulder height in good natural light" not "get more videos"."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.3
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    print("\n🧠 COMPENSATION PROFILE SYNTHESIS")
    print("="*60)
    profile = synthesize_compensation_profile()
    print(profile)
    print("\n📋 CAPTURE RECOMMENDATIONS")
    print("="*60)
    recs = get_capture_recommendations()
    print(recs)
