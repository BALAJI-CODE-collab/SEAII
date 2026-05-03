"""Premium Streamlit UI for steering-angle inference."""

from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT_DIR / "images"

API_BASE_URL = os.getenv("API_BASE_URL")
if not API_BASE_URL:
    raise ValueError("API_BASE_URL is not set")
PREDICT_URL = f"{API_BASE_URL}/predict"
BATCH_URL = f"{API_BASE_URL}/predict/batch"
BENCHMARK_URL = f"{API_BASE_URL}/benchmark"


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-a: #07111f;
            --bg-b: #10233f;
            --glass: rgba(255, 255, 255, 0.10);
            --glass-strong: rgba(255, 255, 255, 0.16);
            --line: rgba(255, 255, 255, 0.20);
            --text: #f8fafc;
            --muted: #b7c4d6;
            --accent: #38bdf8;
            --accent-2: #22c55e;
            --danger: #fb7185;
            --warning: #f59e0b;
        }

        .stApp {
            background:
                radial-gradient(circle at 18% 12%, rgba(56, 189, 248, 0.28), transparent 28%),
                radial-gradient(circle at 88% 4%, rgba(34, 197, 94, 0.18), transparent 24%),
                linear-gradient(145deg, var(--bg-a), var(--bg-b) 55%, #050816);
            color: var(--text);
        }

        .main .block-container {
            max-width: 1180px;
            padding-top: 1.4rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3, p, label, span {
            letter-spacing: 0;
        }

        .glass {
            background: var(--glass);
            border: 1px solid var(--line);
            border-radius: 22px;
            box-shadow: 0 24px 80px rgba(0, 0, 0, 0.32);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
        }

        @keyframes fadeUp {
            from {
                opacity: 0;
                transform: translateY(16px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes arrowPulse {
            0%, 100% {
                opacity: 0.5;
                transform: translateX(0);
            }
            50% {
                opacity: 1;
                transform: translateX(4px);
            }
        }

        .hero {
            min-height: 410px;
            padding: 2.6rem;
            display: flex;
            align-items: flex-end;
            overflow: hidden;
            position: relative;
            margin-bottom: 1.35rem;
            animation: fadeUp 620ms ease both;
        }

        .hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                linear-gradient(90deg, rgba(3, 7, 18, 0.94), rgba(7, 17, 31, 0.64) 46%, rgba(7, 17, 31, 0.24)),
                linear-gradient(180deg, rgba(7, 17, 31, 0.08), rgba(7, 17, 31, 0.90)),
                var(--hero-image, linear-gradient(135deg, rgba(56,189,248,.35), rgba(34,197,94,.12)));
            background-size: cover;
            background-position: center;
            z-index: 0;
        }

        .hero-content {
            position: relative;
            z-index: 1;
            max-width: 780px;
            text-align: left;
            animation: fadeUp 780ms ease 120ms both;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            color: #dff7ff;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.38);
            border-radius: 999px;
            padding: 0.45rem 0.8rem;
            font-size: 0.78rem;
            font-weight: 800;
            margin-bottom: 1rem;
            text-transform: uppercase;
        }

        .hero h1 {
            color: var(--text);
            font-size: clamp(3rem, 6vw, 5.8rem);
            line-height: 1;
            margin: 0 0 0.8rem;
            font-weight: 840;
        }

        .hero p {
            color: #94a3b8;
            font-size: 1.12rem;
            line-height: 1.7;
            margin: 0;
            max-width: 680px;
        }

        .section-title {
            color: var(--text);
            font-size: 1.05rem;
            font-weight: 720;
            margin: 0 0 0.75rem;
        }

        .soft-card {
            padding: 1.15rem;
            min-height: 100%;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 1.2rem 0;
            animation: fadeUp 660ms ease 180ms both;
        }

        .metric-card {
            padding: 1.05rem;
            position: relative;
            overflow: hidden;
        }

        .metric-card::after {
            content: "";
            position: absolute;
            inset: auto -20% -45% -20%;
            height: 80%;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.20), transparent 64%);
            opacity: 0.65;
            pointer-events: none;
        }

        .metric-card:hover {
            transform: translateY(-4px) scale(1.015);
            border-color: rgba(56, 189, 248, 0.42);
            box-shadow: 0 28px 90px rgba(56, 189, 248, 0.16);
        }

        .metric-card span {
            color: var(--muted);
            display: block;
            font-size: 0.72rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
            text-transform: uppercase;
        }

        .metric-card strong {
            color: var(--text);
            display: block;
            font-size: 1.12rem;
            overflow-wrap: anywhere;
            position: relative;
            z-index: 1;
        }

        .metric-icon {
            display: inline-grid;
            place-items: center;
            width: 2.2rem;
            height: 2.2rem;
            border-radius: 14px;
            margin-bottom: 0.85rem;
            background: rgba(255, 255, 255, 0.12);
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.18);
            font-size: 1.05rem;
        }

        .status-dot {
            display: inline-block;
            width: 0.62rem;
            height: 0.62rem;
            border-radius: 999px;
            margin-right: 0.45rem;
            background: var(--accent-2);
            box-shadow: 0 0 22px rgba(34, 197, 94, 0.75);
        }

        .status-dot.offline {
            background: var(--danger);
            box-shadow: 0 0 22px rgba(251, 113, 133, 0.65);
        }

        .visual-shell {
            border: 1px solid var(--line);
            border-radius: 18px;
            overflow: hidden;
            background: rgba(255, 255, 255, 0.07);
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.24);
        }

        .visual-fallback {
            min-height: 190px;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 1.2rem;
            color: var(--muted);
            background:
                linear-gradient(135deg, rgba(56, 189, 248, 0.20), transparent),
                linear-gradient(45deg, rgba(255,255,255,0.08), rgba(255,255,255,0.02));
        }

        .result-card {
            padding: 1.25rem;
            margin-top: 1rem;
            animation: fadeUp 420ms ease both;
        }

        .result-highlight {
            padding: 1rem;
            border-radius: 20px;
            background:
                linear-gradient(var(--bg-a), var(--bg-a)) padding-box,
                linear-gradient(135deg, rgba(56, 189, 248, 0.92), rgba(34, 197, 94, 0.92)) border-box;
            border: 1px solid transparent;
            box-shadow: 0 20px 70px rgba(34, 197, 94, 0.14);
        }

        .prediction-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            align-items: start;
        }

        .stButton > button {
            background: linear-gradient(135deg, #38bdf8, #22c55e);
            color: #03111f;
            border: 0;
            border-radius: 999px;
            font-weight: 800;
            min-height: 3rem;
            box-shadow: 0 16px 36px rgba(56, 189, 248, 0.25);
        }

        .stButton > button:hover {
            color: #03111f;
            filter: brightness(1.07);
            transform: translateY(-1px);
        }

        div[data-testid="stFileUploader"] section {
            background: rgba(255, 255, 255, 0.08);
            border: 1px dashed rgba(255, 255, 255, 0.34);
            border-radius: 24px;
            min-height: 190px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
        }

        div[data-testid="stFileUploader"] section:hover {
            border-color: rgba(56, 189, 248, 0.72);
            box-shadow: 0 0 42px rgba(56, 189, 248, 0.13);
            transform: translateY(-2px);
        }

        div[data-testid="stFileUploader"] label,
        div[data-testid="stFileUploader"] small {
            color: var(--muted);
        }

        [data-testid="stSidebar"] {
            background: rgba(3, 10, 20, 0.72);
            border-right: 1px solid var(--line);
        }

        [data-testid="stMetricValue"] {
            color: var(--text);
        }

        .pipeline {
            display: grid;
            grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
            align-items: center;
            gap: 0.75rem;
            margin: 1rem 0 1.2rem;
        }

        .pipeline-step {
            min-height: 112px;
            padding: 1rem;
            border-radius: 20px;
            background: rgba(255, 255, 255, 0.09);
            border: 1px solid rgba(255, 255, 255, 0.18);
            text-align: center;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.10);
        }

        .pipeline-step b {
            color: var(--text);
            display: block;
            font-size: 0.98rem;
            margin: 0.35rem 0;
        }

        .pipeline-step span {
            color: var(--muted);
            font-size: 0.78rem;
        }

        .pipeline-arrow {
            color: var(--accent);
            font-size: 1.55rem;
            font-weight: 900;
            animation: arrowPulse 1.6s ease-in-out infinite;
        }

        .ready-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border-radius: 999px;
            padding: 0.42rem 0.75rem;
            margin: 0.65rem 0 0.35rem;
            color: #dcfce7;
            background: rgba(34, 197, 94, 0.14);
            border: 1px solid rgba(34, 197, 94, 0.36);
            font-size: 0.82rem;
            font-weight: 760;
        }

        .upload-frame img,
        .result-card img {
            border-radius: 18px;
            box-shadow: 0 18px 55px rgba(0, 0, 0, 0.34);
        }

        .sidebar-panel {
            padding: 0.85rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.14);
            margin-bottom: 0.9rem;
        }

        .sidebar-panel h4 {
            color: var(--text);
            margin: 0 0 0.5rem;
            font-size: 0.98rem;
        }

        .sidebar-panel p {
            color: var(--muted);
            margin: 0.25rem 0;
            font-size: 0.88rem;
        }

        @media (max-width: 820px) {
            .hero {
                min-height: 300px;
                padding: 1.35rem;
            }

            .metric-grid,
            .prediction-row,
            .pipeline {
                grid-template-columns: 1fr;
            }

            .pipeline-arrow {
                transform: rotate(90deg);
                text-align: center;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def asset_path(filename: str) -> Path:
    return IMAGE_DIR / filename


def image_url_style(path: Path) -> str:
    if not path.exists():
        return ""
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f' style="--hero-image: url(\'data:{mime_type};base64,{encoded}\');"'


def render_visual(filename: str, fallback: str, *, width: int | None = None) -> None:
    path = asset_path(filename)
    st.markdown('<div class="visual-shell">', unsafe_allow_html=True)
    if path.exists():
        st.image(str(path), use_container_width=width is None, width=width)
    else:
        st.markdown(f'<div class="visual-fallback">{fallback}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def get_status() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=5)
        health.raise_for_status()
        dataset = requests.get(f"{API_BASE_URL}/dataset/status", timeout=30)
        dataset.raise_for_status()
        return health.json(), dataset.json()
    except requests.exceptions.RequestException:
        return None, None


def predict_image(image_bytes: bytes, filename: str, content_type: str) -> dict[str, Any]:
    files = {"file": (filename, image_bytes, content_type)}
    response = requests.post(PREDICT_URL, files=files, timeout=30)
    response.raise_for_status()
    return response.json()


def predict_batch(uploaded_files: list[st.runtime.uploaded_file_manager.UploadedFile]) -> dict[str, Any]:
    files = [("files", (file.name, file.getvalue(), file.type or "image/jpeg")) for file in uploaded_files]
    response = requests.post(BATCH_URL, files=files, timeout=60)
    response.raise_for_status()
    return response.json()


def run_benchmark() -> dict[str, Any]:
    response = requests.get(BENCHMARK_URL, timeout=30)
    response.raise_for_status()
    return response.json()


def format_latency(value: Any) -> str:
    return f"{value:.2f} ms" if isinstance(value, int | float) else "n/a"


def render_hero() -> None:
    st.markdown(
        f"""
        <section class="hero glass"{image_url_style(asset_path("hero.jpg"))}>
            <div class="hero-content">
                <div class="hero-badge">Production ML System</div>
                <h1>Steering Angle Predictor</h1>
                <p>
                    Production-style computer vision inference for road images,
                    powered by FastAPI and local ONNX Runtime.
                </p>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_status_panel(health: dict[str, Any] | None, dataset: dict[str, Any] | None) -> None:
    api_online = health is not None
    runtime = str(health.get("runtime", "unknown")).upper() if health else "OFFLINE"
    provider = str(health.get("onnx_provider", "unknown")) if health else "n/a"
    dataset_size = f"{dataset.get('total_mb', 0)} MB" if dataset else "n/a"
    triton_state = "Disabled"
    dot_class = "" if api_online else " offline"

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card glass"><div class="metric-icon">OK</div><span>API Status</span><strong><i class="status-dot{dot_class}"></i>{"Online" if api_online else "Offline"}</strong></div>
            <div class="metric-card glass"><div class="metric-icon">RT</div><span>Runtime</span><strong>{runtime}</strong></div>
            <div class="metric-card glass"><div class="metric-icon">TR</div><span>Triton</span><strong>{triton_state}</strong></div>
            <div class="metric-card glass"><div class="metric-icon">DS</div><span>Dataset</span><strong>{dataset_size}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_online:
        st.error("Backend is offline. Start FastAPI on http://localhost:8001 and refresh.")
    if dataset is not None and not dataset.get("is_ready", False):
        st.warning(str(dataset.get("message", "Dataset is not ready.")))

    with st.sidebar:
        st.header("Steering AI")
        st.markdown(
            f"""
            <div class="sidebar-panel">
                <h4>System Info</h4>
                <p>Runtime: <b>{runtime}</b></p>
                <p>Provider: <b>{provider}</b></p>
                <p>Triton: <b>Disabled</b></p>
            </div>
            <div class="sidebar-panel">
                <h4>Backend Info</h4>
                <p>API: <b>{"Online" if api_online else "Offline"}</b></p>
                <p>Base URL:<br><b>{API_BASE_URL}</b></p>
                <p>Dataset: <b>{dataset_size}</b></p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_pipeline() -> None:
    st.markdown(
        """
        <div class="soft-card glass">
            <p class="section-title">Model Pipeline</p>
            <div class="pipeline">
                <div class="pipeline-step"><div class="metric-icon">UP</div><b>Upload</b><span>Road image input</span></div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step"><div class="metric-icon">API</div><b>Backend</b><span>FastAPI preprocessing</span></div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step"><div class="metric-icon">AI</div><b>Triton / ONNX</b><span>ONNX Runtime active</span></div>
                <div class="pipeline-arrow">→</div>
                <div class="pipeline-step"><div class="metric-icon">OUT</div><b>Prediction</b><span>Angle + explanation</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_context_sections() -> None:
    model_col, dataset_col = st.columns([1, 1], gap="large")

    with model_col:
        st.markdown('<div class="soft-card glass">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">About Model</p>', unsafe_allow_html=True)
        render_visual("ai_model.png", "CNN steering model visual<br>images/ai_model.png", width=300)
        st.write("CNN-based model predicts steering angle from road-facing camera images.")
        st.markdown("</div>", unsafe_allow_html=True)

    with dataset_col:
        st.markdown('<div class="soft-card glass">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">Sample Dataset</p>', unsafe_allow_html=True)
        render_visual("dataset.png", "Dataset preview<br>images/dataset.png")
        st.write("Preview the driving-image domain before uploading your own sample.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_upload_section() -> list[st.runtime.uploaded_file_manager.UploadedFile]:
    st.markdown('<div class="soft-card glass">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Image Upload</p>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop road images here",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="Upload one image for a single prediction or multiple images for batch inference.",
    )
    if uploaded_files:
        st.markdown('<div class="ready-pill">Ready for prediction</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    return uploaded_files


def render_single_prediction(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> None:
    st.markdown('<div class="result-card glass">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Prediction Output</p>', unsafe_allow_html=True)

    preview_col, result_col = st.columns([1.05, 0.95], gap="large")
    with preview_col:
        st.markdown('<div class="upload-frame">', unsafe_allow_html=True)
        st.image(uploaded_file.getvalue(), caption="Input Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with result_col:
        if st.button("Predict steering angle", use_container_width=True):
            with st.spinner("Running inference..."):
                try:
                    prediction = predict_image(
                        uploaded_file.getvalue(),
                        uploaded_file.name,
                        uploaded_file.type or "image/jpeg",
                    )
                except requests.exceptions.ConnectionError:
                    st.error(f"Could not connect to backend at {API_BASE_URL}.")
                except requests.exceptions.HTTPError as exc:
                    detail = exc.response.text if exc.response is not None else str(exc)
                    st.error(f"Backend error: {detail}")
                except requests.exceptions.RequestException as exc:
                    st.error(f"Request failed: {exc}")
                else:
                    st.markdown('<div class="result-highlight">', unsafe_allow_html=True)
                    st.metric("Steering angle", f"{float(prediction['steering_angle']):.4f}")
                    st.write(f"**Runtime:** {str(prediction.get('runtime', 'unknown')).upper()}")
                    st.write(f"**Backend:** {prediction.get('model_backend', 'unknown')}")
                    st.info(str(prediction.get("explanation", "No explanation returned.")))
                    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def render_batch_prediction(uploaded_files: list[st.runtime.uploaded_file_manager.UploadedFile]) -> None:
    st.markdown('<div class="result-card glass">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Batch Prediction</p>', unsafe_allow_html=True)

    preview_columns = st.columns(min(len(uploaded_files), 3))
    for index, uploaded_file in enumerate(uploaded_files):
        with preview_columns[index % len(preview_columns)]:
            st.markdown('<div class="upload-frame">', unsafe_allow_html=True)
            st.image(uploaded_file.getvalue(), caption=uploaded_file.name, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Predict batch", use_container_width=True):
        with st.spinner("Running batch inference..."):
            try:
                prediction = predict_batch(uploaded_files)
            except requests.exceptions.ConnectionError:
                st.error(f"Could not connect to backend at {API_BASE_URL}.")
            except requests.exceptions.HTTPError as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Backend error: {detail}")
            except requests.exceptions.RequestException as exc:
                st.error(f"Request failed: {exc}")
            else:
                st.success(f"Batch inference complete: {prediction.get('count', 0)} images")
                result_cols = st.columns(min(len(prediction.get("predictions", [])), 4) or 1)
                for index, value in enumerate(prediction.get("predictions", []), start=1):
                    with result_cols[(index - 1) % len(result_cols)]:
                        st.metric(f"Image {index}", f"{float(value):.4f}")
                st.write(f"**Runtime:** {str(prediction.get('runtime', 'unknown')).upper()}")

    st.markdown("</div>", unsafe_allow_html=True)


def render_benchmark_section() -> None:
    st.markdown('<div class="soft-card glass">', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Performance Benchmark</p>', unsafe_allow_html=True)
    visual_col, action_col = st.columns([0.85, 1.15], gap="large")

    with visual_col:
        render_visual("performance.png", "Performance visual<br>images/performance.png", width=250)

    with action_col:
        st.write("Measure current ONNX Runtime latency from the backend benchmark endpoint.")
        st.write("Triton is disabled for this build because the active ONNX export runs natively through ONNX Runtime.")
        if st.button("Run benchmark", use_container_width=True):
            with st.spinner("Measuring inference latency..."):
                try:
                    benchmark = run_benchmark()
                except requests.exceptions.RequestException as exc:
                    st.error(f"Benchmark failed: {exc}")
                else:
                    onnx_latency = benchmark.get("onnx_latency_ms")
                    triton_latency = benchmark.get("triton_latency_ms")
                    chart_data = pd.DataFrame(
                        {
                            "Runtime": ["Triton GPU", "ONNX CPU"],
                            "Latency ms": [
                                float(triton_latency) if isinstance(triton_latency, int | float) else 0.0,
                                float(onnx_latency) if isinstance(onnx_latency, int | float) else 0.0,
                            ],
                        }
                    ).set_index("Runtime")

                    st.markdown('<div class="result-highlight">', unsafe_allow_html=True)
                    st.write("**GPU vs CPU Performance**")
                    st.bar_chart(chart_data)
                    cols = st.columns(2)
                    cols[0].metric("ONNX latency", format_latency(onnx_latency))
                    cols[1].metric("Triton latency", format_latency(triton_latency))
                    st.caption(f"Provider: {benchmark.get('onnx_provider', 'unknown')}")
                    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Steering Angle Predictor", layout="wide")
    apply_styles()

    render_hero()
    health, dataset = get_status()
    render_status_panel(health, dataset)
    render_pipeline()
    render_context_sections()

    uploaded_files = render_upload_section()
    if not uploaded_files:
        st.info("Upload one or more road images to begin inference.")
    elif len(uploaded_files) == 1:
        render_single_prediction(uploaded_files[0])
    else:
        render_batch_prediction(uploaded_files)

    render_benchmark_section()


if __name__ == "__main__":
    main()
