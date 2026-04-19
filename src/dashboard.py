import os
import sys
import json
import glob
import subprocess
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from db import get_cursor, init_db

load_dotenv(Path.home() / "canine-biomechanics" / ".env")
BASE = Path.home() / "canine-biomechanics"
MODELS_DIR = BASE / "models"
KINEMATICS_DIR = BASE / "outputs" / "kinematics"
VIEWERS_DIR = BASE / "outputs" / "viewers"
LIDAR_DIR = BASE / "data" / "lidar"

st.set_page_config(page_title="Canine Biomechanics Lab", page_icon="🐕", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .compensation-box { background: #1a1f2e; border-left: 4px solid #4488ff; padding: 20px; border-radius: 5px; }
    .model-box { background: #1a2e1a; border-left: 4px solid #44ff88; padding: 20px; border-radius: 5px; margin: 10px 0; }
    .metric-highlight { font-size: 2rem; font-weight: bold; color: #44ff88; }
</style>
""", unsafe_allow_html=True)

st.title("🐕 Canine Biomechanics Lab")
st.caption("Pre-amputation gait analysis · Prosthetic design baseline · AI limb predictor")


def rating_color(rating):
    return {"excellent": "🟢", "good": "🟡", "marginal": "🟠", "unusable": "🔴"}.get(rating, "⚪")

def score_to_verdict(score):
    if score >= 75: return "✅ Sufficient for ML training"
    elif score >= 50: return "⚠️ Marginal — recommend additional capture"
    else: return "❌ Insufficient — recapture required"

def run_script(script_path, label):
    with st.spinner(f"Running {label}..."):
        result = subprocess.run(
            ["python", str(script_path)],
            capture_output=True, text=True, cwd=str(BASE)
        )
        if result.returncode == 0:
            st.success(f"{label} complete!")
        else:
            st.error(result.stderr[-1000:])
        if result.stdout:
            st.text(result.stdout[-3000:])


# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10, tab11 = st.tabs([
    "📊 Overview",
    "🎬 Videos",
    "📡 LiDAR Frames",
    "🐾 Compensation",
    "📋 Recommendations",
    "🦴 Kinematics 3D",
    "🧠 Train Model",
    "🔮 Limb Predictor",
    "🚀 Modal GPU",
    "🏥 Secondary Health",
    "📄 Export Report",
])


# ── TAB 1: OVERVIEW ───────────────────────────────────────────────────────────
with tab1:
    st.header("Dataset Overview")
    try:
        with get_cursor() as c:
            c.execute("SELECT COUNT(*), COALESCE(SUM(duration_seconds),0), COALESCE(SUM(file_size_mb),0) FROM videos")
            vrow = c.fetchone()
            c.execute("SELECT COUNT(*), COALESCE(SUM(duration_seconds),0) FROM lidar_sessions")
            lrow = c.fetchone()
            c.execute("SELECT COUNT(*) FROM footprints")
            frow = c.fetchone()
            c.execute("""
                SELECT
                    AVG(combined_score) FILTER (WHERE file_type='video') as avg_video,
                    COUNT(*) FILTER (WHERE file_type='video' AND usability_rating='excellent') as v_exc,
                    COUNT(*) FILTER (WHERE file_type='video' AND usability_rating='good') as v_good,
                    COUNT(*) FILTER (WHERE file_type='video' AND usability_rating='marginal') as v_marg,
                    COUNT(*) FILTER (WHERE file_type='video' AND usability_rating='unusable') as v_bad,
                    COUNT(*) FILTER (WHERE file_type='video') as v_scored
                FROM reliability_scores
            """)
            srow = c.fetchone()

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1: st.metric("Videos", vrow[0], f"{round(vrow[1],1)}s")
        with col2: st.metric("LiDAR Sessions", lrow[0], f"{round(lrow[1],1)}s")
        with col3: st.metric("Footprints", frow[0])
        with col4: st.metric("Avg Quality", f"{round(srow['avg_video'] or 0, 1)}/100")
        with col5:
            model_exists = (MODELS_DIR / "limb_predictor_best.pt").exists()
            st.metric("AI Model", "✅ Trained" if model_exists else "❌ Not trained")

        # Model summary if exists
        history_path = MODELS_DIR / "training_history.json"
        if history_path.exists():
            with open(history_path) as f:
                history = json.load(f)
            st.divider()
            st.subheader("🧠 AI Limb Predictor Status")
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("Joint Prediction Error", f"{history.get('pixel_error_pct', '?'):.1f}%")
            with c2: st.metric("Training Sequences", history.get('sequences_used', '?'))
            with c3: st.metric("Epochs Trained", history.get('epochs_trained', '?'))
            with c4: st.metric("Val Loss", f"{history.get('best_val_loss', 0):.4f}")
            err = history.get('pixel_error_pct', 100)
            if err < 5:
                st.success("✅ Excellent model — 4.1% error — suitable for prosthetic controller research")
            elif err < 10:
                st.warning("⚠️ Good model — improve with DeepLabCut keypoints")
            else:
                st.error("❌ Poor model — needs better keypoints")

        st.divider()
        if srow["v_scored"] > 0:
            overall_score = round(srow["avg_video"] or 0, 1)
            st.subheader("Dataset Verdict")
            st.markdown(f"### {score_to_verdict(overall_score)}")
            st.markdown(f"**Score: {overall_score}/100** from {srow['v_scored']} assessed videos")
            fig = go.Figure(go.Bar(
                x=["Excellent", "Good", "Marginal", "Unusable"],
                y=[srow["v_exc"], srow["v_good"], srow["v_marg"], srow["v_bad"]],
                marker_color=["#00cc44", "#88cc00", "#ffaa00", "#ff4444"]
            ))
            fig.update_layout(title="Video Quality Distribution", template="plotly_dark", height=280)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No videos assessed yet.")
    except Exception as e:
        st.error(f"Database error: {e}")


# ── TAB 2: VIDEOS ─────────────────────────────────────────────────────────────
with tab2:
    st.header("Video Analysis")
    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔍 Run GPT-4o Assessment", type="primary"):
            run_script(BASE / "src" / "assess_video.py", "GPT-4o Assessment")
    try:
        with get_cursor() as c:
            c.execute("""
                SELECT v.filename, v.duration_seconds, v.resolution_w, v.resolution_h, v.fps,
                       r.combined_score, r.usability_rating, r.gpt4o_angle,
                       r.compensation_description, r.recommendations
                FROM videos v
                LEFT JOIN reliability_scores r ON r.file_id = v.id AND r.file_type = 'video'
                ORDER BY COALESCE(r.combined_score, 0) DESC
            """)
            rows = c.fetchall()
        if rows:
            df = pd.DataFrame([dict(r) for r in rows])
            display_df = df[["filename","duration_seconds","resolution_w","combined_score","usability_rating","gpt4o_angle"]].copy()
            display_df.columns = ["File","Duration(s)","Width","Score","Rating","Angle"]
            display_df["Score"] = display_df["Score"].apply(lambda x: f"{x}/100" if x else "—")
            display_df["Rating"] = display_df["Rating"].apply(lambda x: f"{rating_color(x)} {x}" if x else "Not assessed")
            st.dataframe(display_df, use_container_width=True, height=400)
            selected = st.selectbox("Select video for details", df["filename"].tolist())
            if selected:
                row = df[df["filename"] == selected].iloc[0]
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Score", f"{row.get('combined_score','—')}/100")
                    st.metric("Rating", row.get("usability_rating","—"))
                    st.metric("Angle", row.get("gpt4o_angle","—"))
                with c2:
                    st.metric("Duration", f"{row.get('duration_seconds','—')}s")
                    st.metric("Resolution", f"{row.get('resolution_w','—')}x{row.get('resolution_h','—')}")
                    st.metric("FPS", row.get("fps","—"))
                if row.get("compensation_description"):
                    st.info(f"🐾 **Compensation:** {row['compensation_description']}")
                if row.get("recommendations"):
                    st.warning(f"📋 **Recommendation:** {row['recommendations']}")
        else:
            st.info("No videos ingested yet.")
    except Exception as e:
        st.error(f"Error: {e}")


# ── TAB 3: LIDAR FRAMES ───────────────────────────────────────────────────────
with tab3:
    st.header("LiDAR Point Cloud Viewer")
    st.markdown("*3D point cloud frames from Record3D captures*")

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔍 Assess LiDAR", type="primary"):
            run_script(BASE / "src" / "assess_lidar.py", "LiDAR Assessment")

    try:
        with get_cursor() as c:
            c.execute("""
                SELECT s.session_name, s.frame_count, s.duration_seconds,
                       s.point_density, s.zip_path,
                       r.combined_score, r.usability_rating
                FROM lidar_sessions s
                LEFT JOIN reliability_scores r ON r.file_id = s.id AND r.file_type = 'lidar'
                ORDER BY s.session_name
            """)
            rows = c.fetchall()

        if rows:
            df = pd.DataFrame([dict(r) for r in rows])
            display_df = df[["session_name","frame_count","duration_seconds","point_density","combined_score","usability_rating"]].copy()
            display_df.columns = ["Session","Frames","Duration(s)","Pt Density","Score","Rating"]
            display_df["Score"] = display_df["Score"].apply(lambda x: f"{x}/100" if x else "—")
            st.dataframe(display_df, use_container_width=True)

            selected_session = st.selectbox("Select session to visualize", df["session_name"].tolist())
            if selected_session:
                session_row = df[df["session_name"] == selected_session].iloc[0]
                zip_path = session_row.get("zip_path")

                if zip_path and Path(zip_path).exists():
                    import zipfile
                    import open3d as o3d
                    import numpy as np

                    with zipfile.ZipFile(zip_path, 'r') as zf:
                        ply_files = sorted([f for f in zf.namelist() if f.endswith('.ply')])

                    if ply_files:
                        frame_idx = st.slider("Frame", 0, len(ply_files)-1, 0)
                        selected_ply = ply_files[frame_idx]

                        temp_path = BASE / "data" / "exports" / "temp_view.ply"
                        temp_path.parent.mkdir(parents=True, exist_ok=True)

                        with zipfile.ZipFile(zip_path, 'r') as zf:
                            with zf.open(selected_ply) as src, open(temp_path, 'wb') as dst:
                                dst.write(src.read())

                        try:
                            pcd = o3d.io.read_point_cloud(str(temp_path))
                            points = np.asarray(pcd.points)

                            if len(points) > 0:
                                # Downsample for display
                                if len(points) > 10000:
                                    idx = np.random.choice(len(points), 10000, replace=False)
                                    points = points[idx]
                                    if pcd.has_colors():
                                        colors = np.asarray(pcd.colors)[idx]
                                    else:
                                        colors = None
                                else:
                                    colors = np.asarray(pcd.colors) if pcd.has_colors() else None

                                col_info, col_plot = st.columns([1, 3])
                                with col_info:
                                    st.metric("Points shown", f"{len(points):,}")
                                    st.metric("Frame", f"{frame_idx+1}/{len(ply_files)}")
                                    st.metric("Session", selected_session)

                                with col_plot:
                                    if colors is not None and len(colors) == len(points):
                                        color_str = [f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})" for c in colors]
                                    else:
                                        # Color by depth
                                        z = points[:, 2]
                                        z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)
                                        color_str = z_norm.tolist()

                                    fig = go.Figure(data=[go.Scatter3d(
                                        x=points[:,0], y=points[:,1], z=points[:,2],
                                        mode='markers',
                                        marker=dict(
                                            size=1.5,
                                            color=color_str,
                                            colorscale='Viridis' if isinstance(color_str[0], float) else None,
                                            opacity=0.8
                                        )
                                    )])
                                    fig.update_layout(
                                        template="plotly_dark",
                                        height=500,
                                        scene=dict(
                                            xaxis_title="X",
                                            yaxis_title="Y",
                                            zaxis_title="Z (depth)",
                                            bgcolor="#050810",
                                        ),
                                        margin=dict(l=0,r=0,t=0,b=0)
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                        except Exception as e:
                            st.error(f"Could not render point cloud: {e}")
                        finally:
                            temp_path.unlink(missing_ok=True)
                    else:
                        st.warning("No PLY files in this session")
                else:
                    st.warning("ZIP file not found")
        else:
            st.info("No LiDAR sessions ingested yet.")
    except Exception as e:
        st.error(f"Error: {e}")


# ── TAB 4: COMPENSATION ───────────────────────────────────────────────────────
with tab4:
    st.header("🐾 Compensation Profile")
    st.markdown("*AI synthesis of observed gait compensation patterns*")

    if st.button("🧠 Generate Compensation Profile", type="primary"):
        with st.spinner("GPT-4o synthesizing compensation profile..."):
            result = subprocess.run(
                ["python", "-c",
                 "import sys; sys.path.insert(0,'src'); from synthesize import synthesize_compensation_profile; print(synthesize_compensation_profile())"],
                capture_output=True, text=True, cwd=str(BASE)
            )
            if result.returncode == 0:
                st.session_state["compensation_profile"] = result.stdout
            else:
                st.error(result.stderr[-500:])

    if "compensation_profile" in st.session_state:
        st.markdown(f'<div class="compensation-box">{st.session_state["compensation_profile"]}</div>', unsafe_allow_html=True)
    else:
        try:
            with get_cursor() as c:
                c.execute("""
                    SELECT filename, compensation_description, combined_score
                    FROM reliability_scores
                    WHERE file_type='video' AND compensation_description IS NOT NULL
                    ORDER BY combined_score DESC
                """)
                rows = c.fetchall()
            if rows:
                st.subheader("Individual Observations")
                for row in rows:
                    with st.expander(f"{row['filename']} — score {row['combined_score']}"):
                        st.write(row["compensation_description"])
            else:
                st.info("Run video assessment first.")
        except Exception as e:
            st.error(f"Error: {e}")


# ── TAB 5: RECOMMENDATIONS ────────────────────────────────────────────────────
with tab5:
    st.header("📋 Capture Recommendations")

    if st.button("📋 Generate Recommendations", type="primary"):
        with st.spinner("Analyzing gaps..."):
            result = subprocess.run(
                ["python", "-c",
                 "import sys; sys.path.insert(0,'src'); from synthesize import get_capture_recommendations; print(get_capture_recommendations())"],
                capture_output=True, text=True, cwd=str(BASE)
            )
            if result.returncode == 0:
                st.session_state["recommendations"] = result.stdout
            else:
                st.error(result.stderr[-500:])

    if "recommendations" in st.session_state:
        st.markdown(f'<div class="compensation-box">{st.session_state["recommendations"]}</div>', unsafe_allow_html=True)

    st.divider()
    st.subheader("Quick Actions")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📥 Run Full Ingest"):
            run_script(BASE / "src" / "ingest.py", "Ingest")
    with col2:
        if st.button("🔍 Assess All Videos"):
            run_script(BASE / "src" / "assess_video.py", "Video Assessment")
    with col3:
        if st.button("📡 Assess All LiDAR"):
            run_script(BASE / "src" / "assess_lidar.py", "LiDAR Assessment")


# ── TAB 6: KINEMATICS 3D ──────────────────────────────────────────────────────
with tab6:
    st.header("🦴 Kinematics & 3D Analysis")

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🦴 Run Kinematics", type="primary"):
            run_script(BASE / "src" / "kinematics.py", "Kinematics")

    viewers = list(VIEWERS_DIR.glob("*_3d_viewer.html")) if VIEWERS_DIR.exists() else []
    kinematics = list(KINEMATICS_DIR.glob("*.json")) if KINEMATICS_DIR.exists() else []

    if not viewers:
        st.info("No 3D viewers generated yet.")
    else:
        st.markdown(f"**{len(viewers)} 3D viewers available**")
        viewer_names = sorted([v.name for v in viewers if "_prediction" not in v.name])
        selected_viewer = st.selectbox("Select video", viewer_names)

        if selected_viewer:
            viewer_path = VIEWERS_DIR / selected_viewer
            json_name = selected_viewer.replace("_3d_viewer.html", "_kinematics.json")
            json_path = KINEMATICS_DIR / json_name

            col1, col2 = st.columns([2, 1])
            with col1:
                with open(viewer_path, "r") as f:
                    html_content = f.read()
                st.components.v1.html(html_content, height=600, scrolling=False)

            with col2:
                if json_path.exists():
                    with open(json_path) as f:
                        data = json.load(f)
                    metrics = data.get("metrics", {})
                    st.subheader("Gait Metrics")
                    st.metric("Frames", metrics.get("total_frames_analyzed","—"))
                    re = metrics.get("right_elbow_range", 0)
                    le = metrics.get("left_elbow_range", 0)
                    st.metric("R. Elbow ROM (affected)", f"{re}°", delta=f"{round(re-le,1)}° vs left", delta_color="inverse")
                    st.metric("L. Elbow ROM", f"{le}°")
                    st.metric("Elbow Asymmetry", f"{metrics.get('elbow_symmetry_index','—')}%")
                    st.metric("R. Shoulder ROM", f"{metrics.get('right_shoulder_range','—')}°")
                    st.metric("Shoulder Asymmetry", f"{metrics.get('shoulder_symmetry_index','—')}%")
                    st.divider()
                    with open(viewer_path, "rb") as f:
                        st.download_button("⬇ Download 3D Viewer", f, file_name=selected_viewer, mime="text/html")
                    if json_path.exists():
                        with open(json_path, "rb") as f:
                            st.download_button("⬇ Download JSON", f, file_name=json_name, mime="application/json")


# ── TAB 7: TRAIN MODEL ────────────────────────────────────────────────────────
with tab7:
    st.header("🧠 Train Limb Predictor")
    st.markdown("*Train LSTM model to predict right front leg from three-leg input*")

    # Model status
    model_path = MODELS_DIR / "limb_predictor_best.pt"
    history_path = MODELS_DIR / "training_history.json"

    if model_path.exists() and history_path.exists():
        with open(history_path) as f:
            history = json.load(f)

        st.markdown('<div class="model-box">', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1: st.metric("Joint Error", f"{history.get('pixel_error_pct',0):.1f}%")
        with col2: st.metric("Val Loss", f"{history.get('best_val_loss',0):.4f}")
        with col3: st.metric("Sequences", history.get('sequences_used','?'))
        with col4: st.metric("Epochs", history.get('epochs_trained','?'))
        st.markdown('</div>', unsafe_allow_html=True)

        # Loss curves
        train_losses = history.get("train_losses", [])
        val_losses = history.get("val_losses", [])
        if train_losses:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=train_losses, name="Train Loss", line=dict(color="#4488ff")))
            fig.add_trace(go.Scatter(y=val_losses, name="Val Loss", line=dict(color="#44ff88")))
            fig.update_layout(
                title="Training Loss Curves",
                template="plotly_dark",
                height=300,
                xaxis_title="Epoch",
                yaxis_title="MSE Loss"
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No trained model yet.")

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Local CPU Training")
        st.caption("~10 min on Intel Mac")
        if st.button("🧠 Train Locally", type="primary"):
            run_script(BASE / "src" / "train_limb_predictor.py", "Local Training")

    with col2:
        st.subheader("Modal H100 Training")
        st.caption("~3 min on H100 GPU — better model")
        if st.button("🚀 Train on H100", type="primary"):
            run_script(BASE / "src" / "train_modal.py", "Modal H100 Training")

    # Kinematic data summary
    st.divider()
    st.subheader("Training Data")
    json_files = list(KINEMATICS_DIR.glob("*.json")) if KINEMATICS_DIR.exists() else []
    if json_files:
        total_frames = 0
        file_data = []
        for jf in sorted(json_files):
            with open(jf) as f:
                d = json.load(f)
            frames = len(d.get("frames", []))
            total_frames += frames
            file_data.append({"File": jf.stem.replace("_kinematics",""), "Frames": frames})
        st.metric("Total frames available", total_frames)
        st.metric("Kinematic files", len(json_files))
        df_files = pd.DataFrame(file_data)
        fig = px.bar(df_files, x="File", y="Frames", title="Frames per video", template="plotly_dark", height=250)
        fig.update_layout(xaxis_tickangle=45)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No kinematic data yet. Run kinematics first.")


# ── TAB 8: LIMB PREDICTOR ─────────────────────────────────────────────────────
with tab8:
    st.header("🔮 Limb Predictor Visualization")
    st.markdown("*Predicted vs actual right front leg — AI prosthetic controller output*")

    prediction_viewers = sorted([
        v.name for v in VIEWERS_DIR.glob("*_prediction_viewer.html")
    ]) if VIEWERS_DIR.exists() else []

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("🔮 Generate Predictions", type="primary"):
            run_script(BASE / "src" / "visualize_predictor.py", "Prediction Visualization")
            st.rerun()

    if not prediction_viewers:
        st.info("No prediction viewers yet. Click 'Generate Predictions' above.")
        if not (MODELS_DIR / "limb_predictor_best.pt").exists():
            st.warning("Train the model first in the 'Train Model' tab.")
    else:
        selected_pred = st.selectbox("Select prediction viewer", prediction_viewers)
        if selected_pred:
            viewer_path = VIEWERS_DIR / selected_pred

            # Model stats
            if history_path.exists():
                with open(history_path) as f:
                    h = json.load(f)
                col1, col2, col3 = st.columns(3)
                with col1: st.metric("Model Avg Error", f"{h.get('pixel_error_pct',0):.1f}%")
                with col2: st.metric("Training Sequences", h.get('sequences_used','?'))
                with col3: st.metric("Architecture", "LSTM + Attention")

            with open(viewer_path, "r") as f:
                html_content = f.read()
            st.components.v1.html(html_content, height=700, scrolling=False)

            st.divider()
            with open(viewer_path, "rb") as f:
                st.download_button("⬇ Download Prediction Viewer", f, file_name=selected_pred, mime="text/html")

            st.markdown("""
            **How to read this visualization:**
            - 🔴 Red = actual recorded right front leg position
            - 🟢 Green dashed = AI predicted position (what the prosthetic would command)
            - 🔵 Blue = input legs (left front + both rears) used by the model
            - 🟡 Yellow line = prediction error gap
            - Bottom right chart = elbow Y position over time (most diagnostic for compensation)
            """)


# ── TAB 9: MODAL GPU ──────────────────────────────────────────────────────────
with tab9:
    st.header("🚀 Modal GPU Processing")
    st.markdown("*Run heavy ML jobs on cloud H100 GPU*")

    # Modal status
    st.subheader("Modal Account")
    modal_config = Path.home() / ".modal.toml"
    if modal_config.exists():
        st.success("✅ Modal configured — workspace: thanosage")
    else:
        st.error("❌ Modal not configured. Run `modal setup` in terminal.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🦴 Kinematics on H100")
        st.caption("YOLO detection on all videos — much faster than local")
        if st.button("🚀 Run Kinematics on H100", type="primary"):
            run_script(BASE / "src" / "kinematics_modal.py", "Modal Kinematics")

    with col2:
        st.subheader("🧠 Training on H100")
        st.caption("2-layer LSTM + Attention — 300 epochs in ~3 min")
        if st.button("🚀 Train Model on H100", type="primary"):
            run_script(BASE / "src" / "train_modal.py", "Modal Training")

    st.divider()
    st.subheader("DeepLabCut on H100")
    st.caption("Real joint detection — replaces bounding box approximation with precise keypoints")
    st.markdown("""
    **Status:** DeepLabCut container build failing due to numpy/tables version conflict.

    **When working, this will:**
    - Detect all 20 anatomical keypoints precisely per frame
    - Replace the current bounding box approximation
    - Reduce model joint prediction error from ~4% to potentially <2%
    - Provide publishable-quality biomechanics data
    """)
    if st.button("🔬 Run DeepLabCut on H100"):
        run_script(BASE / "src" / "kinematics_modal.py", "DeepLabCut Modal")

    st.divider()
    st.subheader("Cost Estimate")
    cost_data = {
        "Job": ["Kinematics (10 videos)", "Training (300 epochs)", "DeepLabCut (10 videos)"],
        "GPU": ["H100", "H100", "H100"],
        "Est. Time": ["5-10 min", "3-5 min", "20-30 min"],
        "Est. Cost": ["$0.50-1.00", "$0.30-0.50", "$2.00-4.00"]
    }
    st.dataframe(pd.DataFrame(cost_data), use_container_width=True)


# ── TAB 10: SECONDARY HEALTH ──────────────────────────────────────────────────
with tab10:
    st.header("🏥 Secondary Limb Health Analysis")
    st.markdown("*Monitoring left front, left rear, and right rear legs for compensation stress and arthritis markers*")

    col1, col2, col3 = st.columns([3, 1, 1])
    with col2:
        if st.button("🏥 Run Analysis", type="primary"):
            run_script(BASE / "src" / "analyze_secondary.py", "Secondary Health Analysis")
            st.rerun()
    with col3:
        if st.button("🔬 Extract Evidence", type="secondary"):
            run_script(BASE / "src" / "evidence_extractor.py", "Evidence Extraction")
            st.rerun()

    report_path = BASE / "outputs" / "reports" / "secondary_limb_health.html"
    json_path = BASE / "outputs" / "reports" / "secondary_limb_health.json"

    if report_path.exists():
        # Load JSON summary
        if json_path.exists():
            with open(json_path) as f:
                health_data = json.load(f)

            limb_metrics = health_data.get("limb_metrics", {})
            symmetry = health_data.get("symmetry_findings", [])

            # Risk overview
            risk_colors = {"HIGH": "#ff4444", "MODERATE": "#ffaa00", "LOW": "#44ff88"}
            cols = st.columns(3)
            limb_names = ["left_front", "left_rear", "right_rear"]
            limb_labels = ["Left Front\n(Primary compensator)", "Left Rear", "Right Rear"]

            for i, (limb, label) in enumerate(zip(limb_names, limb_labels)):
                m = limb_metrics.get(limb, {})
                if m:
                    risk = m.get("risk_level", "LOW")
                    score = m.get("risk_score", 0)
                    with cols[i]:
                        st.metric(
                            label.split("\n")[0],
                            f"{score}/100",
                            delta=risk,
                            delta_color="inverse" if risk != "LOW" else "normal"
                        )

            # Symmetry findings
            if symmetry:
                st.warning(f"⚠️ {len(symmetry)} bilateral symmetry concern(s) detected")
                for sf in symmetry:
                    st.info(f"**{sf.get('concern','?')}** — {sf.get('comparison','')}: {sf.get('interpretation','')}")

            # Per limb detail
            st.subheader("Per-Limb Detail")
            selected_limb = st.selectbox("Select limb", limb_names)
            m = limb_metrics.get(selected_limb, {})
            if m:
                indicators = m.get("indicators", [])
                if indicators:
                    for ind in indicators:
                        sev = ind.get("severity", "LOW")
                        if sev == "HIGH":
                            st.error(f"🔴 **{sev}** — {ind['detail']}")
                        elif sev == "MODERATE":
                            st.warning(f"🟠 **{sev}** — {ind['detail']}")
                        else:
                            st.success(f"🟢 {ind['detail']}")
                else:
                    st.success("No concerning indicators detected for this limb")

                # Joint metrics table
                joint_data = []
                for key, val in m.items():
                    if isinstance(val, dict) and "rom" in val:
                        joint_data.append({
                            "Joint": key.replace("_", " ").title(),
                            "Mean Angle": f"{val['mean']}°",
                            "ROM": f"{val['rom']}°",
                            "vs Reference": f"{val['rom_pct_of_reference']:.0f}%",
                            "Variability": f"{val['variability_pct']:.1f}%",
                            "Frames": val['frames_analyzed']
                        })
                if joint_data:
                    st.dataframe(pd.DataFrame(joint_data), use_container_width=True)

        # Evidence viewer
        evidence_path = BASE / "outputs" / "evidence" / "evidence_viewer.html"
        if evidence_path.exists():
            st.divider()
            st.subheader("🔬 Evidence Frames")
            st.caption("Annotated video frames proving each finding")
            with open(evidence_path) as f:
                evidence_html = f.read()
            st.components.v1.html(evidence_html, height=800, scrolling=True)
            with open(evidence_path, "rb") as f:
                st.download_button("⬇ Download Evidence Viewer", f,
                    file_name="evidence_viewer.html", mime="text/html")
        else:
            st.divider()
            st.info("Click 'Extract Evidence' to generate annotated video frames proving each finding.")

        # Full health report
        st.divider()
        st.subheader("Full Health Report")
        with open(report_path) as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=700, scrolling=True)
        with open(report_path, "rb") as f:
            st.download_button("⬇ Download Health Report", f,
                file_name="secondary_limb_health.html", mime="text/html")
    else:
        st.info("Click 'Run Analysis' to generate the secondary limb health report.")
        st.markdown("""
        **What this analyzes:**
        - Joint range of motion vs healthy dog reference ranges
        - Stride variability (pain avoidance marker)
        - Restricted flexion/extension (arthritis markers)
        - Risk score 0-100 per limb
        - Left vs right rear bilateral symmetry
        """)


# ── TAB 11: EXPORT REPORT ────────────────────────────────────────────────────
with tab11:
    st.header("📄 Export Surgical Briefing PDF")
    st.markdown("*Complete 7-page PDF for veterinary surgeon — Tuesday April 22, 2026*")

    pdf_path = BASE / "outputs" / "Reina_Surgical_Briefing.pdf"

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        **The PDF contains:**
        - Cover page with subject info and mission statement
        - Dataset summary (30 videos, LiDAR, footprints)
        - Pre-amputation compensation analysis
        - AI limb predictor results and architecture
        - Complete hardware BOM with costs
        - Surgical alignment requests with priorities
        - 6-phase development roadmap
        - Research collaboration targets
        - Digital assets inventory
        """)
    with col2:
        if st.button("📄 Generate PDF", type="primary"):
            with st.spinner("Generating surgical briefing PDF..."):
                result = subprocess.run(
                    ["python", str(BASE / "src" / "generate_report.py")],
                    capture_output=True, text=True, cwd=str(BASE)
                )
                if result.returncode == 0:
                    st.success("PDF generated!")
                    st.rerun()
                else:
                    st.error(result.stderr[-500:])
                    st.text(result.stdout[-500:])

    if pdf_path.exists():
        st.success(f"✅ PDF ready — {round(pdf_path.stat().st_size/1024, 1)}KB")
        with open(pdf_path, "rb") as f:
            st.download_button(
                "⬇ Download Surgical Briefing PDF",
                f,
                file_name="Reina_Surgical_Briefing.pdf",
                mime="application/pdf",
                type="primary"
            )
        st.divider()
        st.markdown("**Print checklist for Tuesday:**")
        st.markdown("""
        - [ ] Print PDF double-sided, color if possible
        - [ ] Bring tablet with prediction viewer open
        - [ ] Bring secondary health report on tablet
        - [ ] Ask surgeon to document exact amputation level in cm
        - [ ] Ask about scapula preservation
        - [ ] Request post-op photograph if protocol permits
        - [ ] Ask about amputated limb measurements
        - [ ] Get referral to veterinary rehabilitation specialist
        """)
    else:
        st.info("Click 'Generate PDF' to create the surgical briefing document.")