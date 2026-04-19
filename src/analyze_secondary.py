"""
Secondary Limb Health Analysis
Analyzes the three healthy legs for signs of:
- Abnormal loading patterns suggesting early arthritis
- Overuse compensation markers
- Joint range of motion asymmetry between healthy limbs
- Gait irregularities in non-affected legs
- Risk scoring for secondary injury

This is critical both pre-amputation (current state) and
post-amputation monitoring (tracking compensation progression).
"""
import sys
import json
import glob
import numpy as np
from pathlib import Path
from datetime import date

BASE = Path.home() / "canine-biomechanics"
KINEMATICS_DIR = BASE / "outputs" / "kinematics"
OUTPUTS_DIR = BASE / "outputs" / "reports"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Joint definitions per limb
LIMBS = {
    "left_front": {
        "joints": ["left_shoulder", "left_elbow", "left_carpus", "left_front_paw"],
        "angle_triplets": [
            ("snout", "left_shoulder", "left_elbow", "shoulder_angle"),
            ("left_shoulder", "left_elbow", "left_front_paw", "elbow_angle"),
        ],
        "role": "PRIMARY compensator — highest secondary injury risk",
        "color": "#44ff88"
    },
    "left_rear": {
        "joints": ["left_hip", "left_stifle", "left_hock", "left_rear_paw"],
        "angle_triplets": [
            ("left_hip", "left_stifle", "left_hock", "stifle_angle"),
            ("left_stifle", "left_hock", "left_rear_paw", "hock_angle"),
        ],
        "role": "Secondary compensator — elevated load",
        "color": "#4488ff"
    },
    "right_rear": {
        "joints": ["right_hip", "right_stifle", "right_hock", "right_rear_paw"],
        "angle_triplets": [
            ("right_hip", "right_stifle", "right_hock", "stifle_angle"),
            ("right_stifle", "right_hock", "right_rear_paw", "hock_angle"),
        ],
        "role": "Tertiary compensator — moderate elevated load",
        "color": "#ff8844"
    },
}

# Healthy dog reference ranges (degrees)
# Based on veterinary biomechanics literature
REFERENCE_RANGES = {
    "shoulder_angle": {"min": 90, "max": 165, "optimal_rom": 60},
    "elbow_angle": {"min": 90, "max": 165, "optimal_rom": 60},
    "stifle_angle": {"min": 90, "max": 160, "optimal_rom": 55},
    "hock_angle": {"min": 100, "max": 165, "optimal_rom": 50},
}

# Arthritis indicators
ARTHRITIS_INDICATORS = {
    "reduced_rom": "Range of motion below 70% of reference — possible joint stiffness",
    "asymmetric_rom": "Left/right asymmetry >20% — possible unilateral joint disease",
    "high_variability": "Stride-to-stride variability >25% — possible pain-avoidance gait",
    "restricted_extension": "Reduced extension — early osteoarthritis marker",
    "restricted_flexion": "Reduced flexion — advanced osteoarthritis marker",
}


def angle_between(p1, p2, p3):
    if any(x is None for x in [p1, p2, p3]):
        return None
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))


def analyze_limb_from_frames(frames, limb_name, limb_config):
    """Extract joint angles and compute health metrics for one limb."""
    angle_sequences = {}

    for frame in frames:
        for p1_name, p2_name, p3_name, angle_name in limb_config["angle_triplets"]:
            p1 = frame.get(p1_name)
            p2 = frame.get(p2_name)
            p3 = frame.get(p3_name)
            angle = angle_between(p1, p2, p3)
            if angle is not None:
                if angle_name not in angle_sequences:
                    angle_sequences[angle_name] = []
                angle_sequences[angle_name].append(angle)

    if not angle_sequences:
        return None

    metrics = {"limb": limb_name, "role": limb_config["role"]}
    indicators = []
    risk_score = 0

    for angle_name, angles in angle_sequences.items():
        if len(angles) < 5:
            continue

        angles_arr = np.array(angles)
        mean_angle = float(np.mean(angles_arr))
        min_angle = float(np.min(angles_arr))
        max_angle = float(np.max(angles_arr))
        rom = max_angle - min_angle
        variability = float(np.std(angles_arr) / mean_angle * 100)

        ref = REFERENCE_RANGES.get(angle_name, {})
        optimal_rom = ref.get("optimal_rom", 50)
        ref_min = ref.get("min", 80)
        ref_max = ref.get("max", 170)

        rom_pct = (rom / optimal_rom * 100) if optimal_rom > 0 else 100

        metrics[angle_name] = {
            "mean": round(mean_angle, 1),
            "min": round(min_angle, 1),
            "max": round(max_angle, 1),
            "rom": round(rom, 1),
            "rom_pct_of_reference": round(rom_pct, 1),
            "variability_pct": round(variability, 1),
            "frames_analyzed": len(angles),
        }

        # Check for arthritis indicators
        if rom_pct < 70:
            indicators.append({
                "type": "reduced_rom",
                "joint": angle_name,
                "severity": "HIGH" if rom_pct < 50 else "MODERATE",
                "detail": f"{angle_name}: ROM {rom:.1f}° = {rom_pct:.0f}% of reference {optimal_rom}°",
                "risk_points": 20 if rom_pct < 50 else 10
            })
            risk_score += 20 if rom_pct < 50 else 10

        if variability > 25:
            indicators.append({
                "type": "high_variability",
                "joint": angle_name,
                "severity": "MODERATE",
                "detail": f"{angle_name}: stride variability {variability:.1f}% — pain-avoidance pattern possible",
                "risk_points": 8
            })
            risk_score += 8

        if min_angle > ref_min + 20:
            indicators.append({
                "type": "restricted_flexion",
                "joint": angle_name,
                "severity": "MODERATE",
                "detail": f"{angle_name}: minimum extension {min_angle:.1f}° — restricted flexion",
                "risk_points": 12
            })
            risk_score += 12

        if max_angle < ref_max - 20:
            indicators.append({
                "type": "restricted_extension",
                "joint": angle_name,
                "severity": "MODERATE",
                "detail": f"{angle_name}: maximum extension {max_angle:.1f}° — restricted extension",
                "risk_points": 10
            })
            risk_score += 10

    metrics["indicators"] = indicators
    metrics["risk_score"] = min(100, risk_score)
    metrics["risk_level"] = (
        "HIGH" if risk_score >= 30 else
        "MODERATE" if risk_score >= 15 else
        "LOW"
    )

    return metrics


def compute_bilateral_symmetry(all_limb_metrics):
    """Compare left vs right rear legs for bilateral asymmetry."""
    lf = all_limb_metrics.get("left_front", {})
    lr = all_limb_metrics.get("left_rear", {})
    rr = all_limb_metrics.get("right_rear", {})

    symmetry_findings = []

    # Compare left rear vs right rear stifle
    lr_stifle = lr.get("stifle_angle", {})
    rr_stifle = rr.get("stifle_angle", {})
    if lr_stifle and rr_stifle:
        lr_rom = lr_stifle.get("rom", 0)
        rr_rom = rr_stifle.get("rom", 0)
        if lr_rom > 0 and rr_rom > 0:
            asym = abs(lr_rom - rr_rom) / max(lr_rom, rr_rom) * 100
            if asym > 20:
                symmetry_findings.append({
                    "comparison": "Left rear vs Right rear stifle ROM",
                    "left": round(lr_rom, 1),
                    "right": round(rr_rom, 1),
                    "asymmetry_pct": round(asym, 1),
                    "concern": "HIGH" if asym > 35 else "MODERATE",
                    "interpretation": "Rear limb asymmetry may indicate unilateral joint disease or compensation pattern"
                })

    # Left front elbow vs reference (should be normal since left front is compensation leg)
    lf_elbow = lf.get("elbow_angle", {})
    if lf_elbow:
        lf_var = lf_elbow.get("variability_pct", 0)
        if lf_var > 20:
            symmetry_findings.append({
                "comparison": "Left front elbow variability",
                "value": round(lf_var, 1),
                "concern": "HIGH" if lf_var > 30 else "MODERATE",
                "interpretation": "High variability in primary compensation leg — early overuse marker"
            })

    return symmetry_findings


def load_all_kinematics():
    """Load all kinematic JSON files and extract frame data."""
    json_files = sorted(glob.glob(str(KINEMATICS_DIR / "*.json")))
    all_frames = []

    for jf in json_files:
        with open(jf) as f:
            data = json.load(f)
        all_frames.extend(data.get("frames", []))

    return all_frames


def generate_html_report(all_limb_metrics, symmetry_findings, total_frames):
    """Generate interactive HTML report for secondary limb analysis."""

    risk_colors = {"HIGH": "#ff4444", "MODERATE": "#ffaa00", "LOW": "#44ff88"}

    limb_sections = ""
    for limb_name, metrics in all_limb_metrics.items():
        if not metrics:
            continue

        risk = metrics.get("risk_level", "LOW")
        risk_score = metrics.get("risk_score", 0)
        risk_color = risk_colors.get(risk, "#44ff88")
        role = metrics.get("role", "")
        indicators = metrics.get("indicators", [])

        joint_rows = ""
        for key, val in metrics.items():
            if isinstance(val, dict) and "rom" in val:
                rom_pct = val.get("rom_pct_of_reference", 100)
                bar_color = "#ff4444" if rom_pct < 50 else "#ffaa00" if rom_pct < 70 else "#44ff88"
                bar_width = min(100, rom_pct)
                joint_rows += f"""
                <tr>
                    <td>{key.replace('_', ' ').title()}</td>
                    <td>{val['mean']}°</td>
                    <td>{val['min']}° — {val['max']}°</td>
                    <td>{val['rom']}°</td>
                    <td>
                        <div style="background:#1a2840;border-radius:3px;overflow:hidden;height:16px;width:120px;">
                            <div style="background:{bar_color};width:{bar_width}%;height:100%;"></div>
                        </div>
                        <span style="font-size:10px;color:{bar_color}">{rom_pct:.0f}% of reference</span>
                    </td>
                    <td style="color:{'#ffaa00' if val['variability_pct'] > 25 else '#44ff88'}">{val['variability_pct']:.1f}%</td>
                </tr>"""

        indicator_html = ""
        for ind in indicators:
            sev_color = "#ff4444" if ind["severity"] == "HIGH" else "#ffaa00"
            indicator_html += f"""
            <div style="background:#1a1f2e;border-left:3px solid {sev_color};padding:8px;margin:4px 0;border-radius:3px;">
                <span style="color:{sev_color};font-weight:bold;font-size:10px;">{ind['severity']}</span>
                <span style="color:#e0e8ff;font-size:10px;margin-left:8px;">{ind['detail']}</span>
            </div>"""

        if not indicator_html:
            indicator_html = '<div style="color:#44ff88;font-size:10px;padding:8px;">No concerning indicators detected</div>'

        limb_sections += f"""
        <div style="background:#0d1525;border:1px solid #1a2840;border-radius:8px;padding:20px;margin:12px 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
                <div>
                    <h3 style="color:#4488ff;font-size:13px;letter-spacing:2px;text-transform:uppercase;margin:0;">
                        {limb_name.replace('_', ' ').upper()}
                    </h3>
                    <div style="color:#888;font-size:10px;margin-top:3px;">{role}</div>
                </div>
                <div style="text-align:right;">
                    <div style="color:{risk_color};font-size:24px;font-weight:bold;">{risk_score}</div>
                    <div style="color:{risk_color};font-size:11px;font-weight:bold;">{risk} RISK</div>
                </div>
            </div>

            <table style="width:100%;border-collapse:collapse;font-size:10px;color:#e0e8ff;margin-bottom:12px;">
                <tr style="background:#1a2840;color:#4488aa;">
                    <th style="padding:6px;text-align:left;">Joint</th>
                    <th style="padding:6px;">Mean Angle</th>
                    <th style="padding:6px;">Range</th>
                    <th style="padding:6px;">ROM</th>
                    <th style="padding:6px;">vs Reference</th>
                    <th style="padding:6px;">Variability</th>
                </tr>
                {joint_rows}
            </table>

            <div style="font-size:10px;color:#4488aa;margin-bottom:6px;letter-spacing:1px;">INDICATORS</div>
            {indicator_html}
        </div>"""

    symmetry_html = ""
    if symmetry_findings:
        for sf in symmetry_findings:
            concern_color = risk_colors.get(sf.get("concern", "LOW"), "#44ff88")
            symmetry_html += f"""
            <div style="background:#1a1f2e;border-left:3px solid {concern_color};padding:10px;margin:6px 0;border-radius:3px;">
                <div style="color:{concern_color};font-weight:bold;font-size:10px;">{sf.get('concern','?')} — {sf.get('comparison','?')}</div>
                <div style="color:#e0e8ff;font-size:10px;margin-top:4px;">{sf.get('interpretation','')}</div>
            </div>"""
    else:
        symmetry_html = '<div style="color:#44ff88;font-size:10px;padding:8px;">No bilateral asymmetry detected between rear limbs</div>'

    overall_risk = max(
        [m.get("risk_score", 0) for m in all_limb_metrics.values() if m],
        default=0
    )
    overall_color = risk_colors.get(
        "HIGH" if overall_risk >= 30 else "MODERATE" if overall_risk >= 15 else "LOW",
        "#44ff88"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Secondary Limb Health Analysis — Reina</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#050810; color:#e0e8ff; font-family:'Courier New',monospace; padding:20px; }}
h1 {{ font-size:16px; color:#4488ff; letter-spacing:3px; text-transform:uppercase; }}
h2 {{ font-size:12px; color:#4488ff; letter-spacing:2px; text-transform:uppercase; margin:20px 0 8px; }}
.header {{ background:#0d1525; border:1px solid #1a2840; border-radius:8px; padding:20px; margin-bottom:20px; }}
.subtitle {{ color:#ff4444; font-size:11px; margin-top:4px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; margin:16px 0; }}
.metric {{ background:#0d1525; border:1px solid #1a2840; border-radius:6px; padding:12px; text-align:center; }}
.metric-val {{ font-size:22px; font-weight:bold; }}
.metric-label {{ font-size:9px; color:#4488aa; margin-top:3px; }}
.section {{ background:#070d1a; border-radius:8px; padding:16px; margin:16px 0; }}
table tr:nth-child(even) {{ background:#070d1a; }}
table tr:hover {{ background:#1a2840; }}
th, td {{ padding:6px 8px; text-align:center; }}
td:first-child {{ text-align:left; }}
.disclaimer {{ background:#1a1f2e; border:1px solid #2a3850; border-radius:6px; padding:12px; margin-top:20px; font-size:9px; color:#888; line-height:1.6; }}
</style>
</head>
<body>

<div class="header">
    <h1>🦴 Secondary Limb Health Analysis</h1>
    <div class="subtitle">Subject: Reina — Golden Retriever | Right Front OSA | Analysis Date: {date.today().strftime('%B %d, %Y')}</div>
    <div style="font-size:10px;color:#888;margin-top:6px;">
        Analyzing left front, left rear, and right rear legs for signs of overuse, 
        compensation-related stress, and early arthritis markers.
        Based on {total_frames:,} frames across kinematic captures.
    </div>
</div>

<div class="grid">
    <div class="metric">
        <div class="metric-val" style="color:{overall_color}">{overall_risk}</div>
        <div class="metric-label">Overall Secondary Risk Score</div>
    </div>
    <div class="metric">
        <div class="metric-val" style="color:#e0e8ff">{total_frames:,}</div>
        <div class="metric-label">Frames Analyzed</div>
    </div>
    <div class="metric">
        <div class="metric-val" style="color:#ffaa00">3</div>
        <div class="metric-label">Limbs Monitored</div>
    </div>
</div>

<div class="section">
    <h2>Clinical Context</h2>
    <div style="font-size:10px;color:#e0e8ff;line-height:1.7;">
        Dogs with unilateral forelimb osteosarcoma develop significant compensatory loading on 
        the remaining three limbs. The left front leg typically bears 35-40% of total body weight 
        (vs normal 25%), increasing risk of elbow osteoarthritis, shoulder instability, and carpal 
        hyperextension. Post-amputation, this load increases further. Early identification of 
        existing joint stress guides rehabilitation planning and long-term monitoring.
    </div>
</div>

<h2>Per-Limb Analysis</h2>
{limb_sections}

<div class="section">
    <h2>Bilateral Symmetry Analysis</h2>
    {symmetry_html}
</div>

<div class="section">
    <h2>Clinical Recommendations</h2>
    <div style="font-size:10px;color:#e0e8ff;line-height:1.8;">
        <div style="margin-bottom:8px;">
            <span style="color:#ff4444;font-weight:bold;">LEFT FRONT LEG — Priority monitoring:</span>
            Primary compensation leg. Recommend radiographic evaluation of elbow and carpus 
            pre-amputation. Post-amputation, monthly monitoring for elbow osteoarthritis development.
            Consider prophylactic joint supplementation (omega-3, glucosamine).
        </div>
        <div style="margin-bottom:8px;">
            <span style="color:#4488ff;font-weight:bold;">REAR LEGS — Secondary monitoring:</span>
            Both rear legs under elevated load. Stifle (cruciate ligament) is primary concern 
            post-amputation in Golden Retrievers. Baseline radiographs recommended.
            Watch for hind-end weakness during recovery.
        </div>
        <div>
            <span style="color:#44ff88;font-weight:bold;">POST-AMPUTATION PROTOCOL:</span>
            Re-run this analysis monthly using the same pipeline on post-amputation gait footage.
            Progression of ROM reduction or variability increase warrants veterinary evaluation.
        </div>
    </div>
</div>

<div class="disclaimer">
    <strong>DISCLAIMER:</strong> This analysis is generated from video-based kinematic approximation 
    using bounding box estimation, not precise joint detection. Results should be interpreted as 
    screening indicators only, not diagnostic findings. Definitive arthritis diagnosis requires 
    radiographic evaluation by a licensed veterinarian. This tool is intended to support clinical 
    decision-making, not replace it. All findings should be discussed with Reina's veterinary team.
</div>

</body>
</html>"""

    return html


def run():
    print("\n🦴 SECONDARY LIMB HEALTH ANALYSIS")
    print("=" * 60)
    print("Analyzing left front, left rear, and right rear legs")
    print("for compensation stress, overuse, and arthritis markers\n")

    all_frames = load_all_kinematics()
    if not all_frames:
        print("❌ No kinematic data found. Run kinematics.py first.")
        return

    print(f"Loaded {len(all_frames):,} frames from kinematic captures\n")

    all_limb_metrics = {}
    for limb_name, limb_config in LIMBS.items():
        print(f"  Analyzing {limb_name}...")
        metrics = analyze_limb_from_frames(all_frames, limb_name, limb_config)
        all_limb_metrics[limb_name] = metrics
        if metrics:
            risk = metrics.get("risk_level", "?")
            score = metrics.get("risk_score", 0)
            indicators = len(metrics.get("indicators", []))
            print(f"    Risk: {risk} ({score}/100) | Indicators: {indicators}")

    print("\n  Computing bilateral symmetry...")
    symmetry_findings = compute_bilateral_symmetry(all_limb_metrics)
    print(f"  Symmetry concerns: {len(symmetry_findings)}")

    # Generate HTML report
    html = generate_html_report(all_limb_metrics, symmetry_findings, len(all_frames))
    html_path = OUTPUTS_DIR / "secondary_limb_health.html"
    with open(html_path, "w") as f:
        f.write(html)
    print(f"\n✅ HTML report: {html_path}")

    # Save JSON data
    json_path = OUTPUTS_DIR / "secondary_limb_health.json"
    with open(json_path, "w") as f:
        json.dump({
            "date": date.today().isoformat(),
            "total_frames": len(all_frames),
            "limb_metrics": all_limb_metrics,
            "symmetry_findings": symmetry_findings,
        }, f, indent=2, default=str)
    print(f"✅ JSON data: {json_path}")

    # Print summary
    print(f"\n📊 SUMMARY")
    print("=" * 60)
    for limb_name, metrics in all_limb_metrics.items():
        if metrics:
            risk = metrics.get("risk_level", "?")
            score = metrics.get("risk_score", 0)
            role = metrics.get("role", "")
            print(f"  {limb_name.upper():15} | Risk: {risk:8} ({score:3}/100) | {role}")

    if symmetry_findings:
        print(f"\n  ⚠️  {len(symmetry_findings)} bilateral symmetry concern(s) detected")

    import subprocess
    subprocess.run(["open", str(html_path)])
    print(f"\nOpened: {html_path.name}")


if __name__ == "__main__":
    run()
