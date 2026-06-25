from __future__ import annotations

import html
import io
import json
import re
import shutil
import subprocess
import tempfile
import textwrap
import zipfile
from pathlib import Path
from typing import Iterable

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from src.datautils.transforms import extract_mel, video_transform
from src.models.detector import AVDeepfakeDetector


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
AVFF_OUTPUTS = ROOT / "baseline-avff" / "outputs"
MAIN_CKPT = OUTPUTS / "fakeavceleb" / "ckpt_best.pt"
NUM_FRAMES = 8
TARGET_FPS = 25
TARGET_SR = 16000
MAX_AUDIO_SECONDS = 12.0


st.set_page_config(
    page_title="EmoSync 智能鉴伪台",
    page_icon="ES",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
        --primary: #4f46e5;
        --primary-light: #e0e7ff;
        --accent: #06b6d4;
        --success: #10b981;
        --success-light: #d1fae5;
        --warning: #f59e0b;
        --warning-light: #fef3c7;
        --danger: #ef4444;
        --danger-light: #fee2e2;
        --background: #f8fafc;
        --card-bg: #ffffff;
        --text-main: #0f172a;
        --text-muted: #64748b;
        --border-color: #e2e8f0;
    }

    /* Overall Layout */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }
    
    /* Headers & Typography */
    h1, h2, h3, h4 {
        color: var(--text-main);
        font-weight: 700;
        letter-spacing: 0;
        margin-top: 1.25rem;
        margin-bottom: 0.75rem;
    }
    
    /* Header Container */
    .header-container {
        background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%);
        border-radius: 16px;
        padding: 2.25rem;
        color: white;
        margin-bottom: 1.75rem;
        box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.12), 0 4px 6px -4px rgba(79, 70, 229, 0.12);
    }
    .header-title {
        font-size: 2.25rem;
        font-weight: 800;
        margin: 0 0 0.5rem 0;
        letter-spacing: 0;
        color: white !important;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .header-subtitle {
        font-size: 1.05rem;
        opacity: 0.9;
        margin: 0 0 1.25rem 0;
        color: #e0e7ff;
    }
    .header-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .header-pill {
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: white;
        border-radius: 9999px;
        padding: 0.25rem 0.8rem;
        font-size: 0.82rem;
        font-weight: 500;
    }

    /* Section Cards */
    .section-band {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin: 0.75rem 0 1.25rem 0;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        border-left: 4px solid var(--primary);
    }
    
    .small-muted {
        color: var(--text-muted);
        font-size: 0.875rem;
        line-height: 1.5;
    }
    
    /* Upload Placeholder */
    .upload-placeholder {
        border: 2px dashed var(--border-color);
        border-radius: 16px;
        padding: 3rem 2rem;
        text-align: center;
        background: #f8fafc;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        margin: 0.5rem 0 1.25rem 0;
        transition: all 0.2s;
    }
    .upload-placeholder:hover {
        border-color: var(--primary);
        background: #f5f3ff;
    }
    .upload-icon {
        font-size: 3rem;
        margin-bottom: 0.75rem;
        animation: float-anim 3s ease-in-out infinite;
    }
    @keyframes float-anim {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-6px); }
        100% { transform: translateY(0px); }
    }
    .upload-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-main);
        margin-bottom: 0.35rem;
    }
    .upload-text {
        font-size: 0.875rem;
        color: var(--text-muted);
        margin-bottom: 0.75rem;
        max-width: 80%;
    }
    .upload-tip {
        font-size: 0.8rem;
        color: var(--text-muted);
        background: #e2e8f0;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        display: inline-block;
    }

    /* Custom Metric Cards */
    .custom-metric-card {
        border-radius: 8px;
        padding: 1rem 1.1rem;
        min-height: 6.6rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
        box-shadow: 0 1px 3px 0 rgba(15, 23, 42, 0.06);
        margin-bottom: 0.85rem;
        border: 1px solid var(--border-color);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .custom-metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.05);
    }
    .custom-metric-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.55rem;
        min-width: 0;
        margin-bottom: 0.55rem;
    }
    .custom-metric-label {
        font-size: 0.82rem;
        color: var(--text-muted);
        font-weight: 600;
        text-transform: none;
        letter-spacing: 0;
        line-height: 1.35;
        white-space: normal;
        word-break: keep-all;
        overflow-wrap: break-word;
    }
    .custom-metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--text-main);
        line-height: 1.18;
        overflow-wrap: anywhere;
    }
    .metric-help {
        flex: 0 0 auto;
        font-size: 0.875rem;
        color: var(--text-muted);
        cursor: help;
        opacity: 0.7;
    }
    .metric-help:hover {
        opacity: 1;
    }

    /* Badges */
    .badge {
        display: inline-block;
        border-radius: 9999px;
        padding: 0.2rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--border-color);
        background: white;
        color: var(--text-main);
    }
    .badge-good {
        background: var(--success-light);
        border-color: #a7f3d0;
        color: #047857;
    }
    .badge-warn {
        background: var(--warning-light);
        border-color: #fde68a;
        color: #b45309;
    }
    .badge-high {
        background: var(--danger-light);
        border-color: #fca5a5;
        color: #b91c1c;
    }
    .badge-neutral {
        background: #f1f5f9;
        border-color: var(--border-color);
        color: var(--text-muted);
    }
    
    /* Result Cards */
    .result-card {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    .result-card-title {
        color: var(--text-muted);
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0;
        margin-bottom: 0.5rem;
    }
    .result-card-file {
        color: var(--text-main);
        font-size: 1.05rem;
        font-weight: 700;
        line-height: 1.4;
        word-break: break-all;
        margin-bottom: 0.75rem;
    }
    .result-card-grid {
        display: grid;
        grid-template-columns: auto 1fr;
        gap: 0.5rem 1rem;
        font-size: 0.9rem;
        margin-bottom: 0.75rem;
        align-items: center;
    }
    .result-card-grid .label {
        color: var(--text-muted);
        font-weight: 500;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.4rem;
    }

    /* Focus & Attention Timeline Cards */
    .focus-item {
        border: 1px solid var(--border-color);
        border-radius: 12px;
        background: var(--card-bg);
        padding: 1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.02);
        border-left: 4px solid var(--primary);
        transition: transform 0.15s;
    }
    .focus-item:hover {
        transform: translateX(4px);
    }
    .focus-item-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.5rem;
    }
    
    /* Insight Cards */
    .insight-card {
        background: var(--card-bg);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        height: 100%;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .insight-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px -2px rgba(0, 0, 0, 0.05);
    }
    .insight-card-title {
        color: var(--text-muted);
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0;
        margin-bottom: 0.5rem;
    }
    .insight-card-value {
        color: var(--text-main);
        font-size: 1.1rem;
        font-weight: 700;
        line-height: 1.45;
        margin-bottom: 0.5rem;
    }
    .insight-card-copy {
        color: var(--text-muted);
        font-size: 0.875rem;
        line-height: 1.5;
    }

    /* Native Overrides for Streamlit */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border-color);
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Chart Cards Overrides */
    div[data-testid="stArrowVegaLiteChart"], div[data-testid="stVegaLiteChart"] {
        background: var(--card-bg) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05) !important;
        margin-bottom: 1rem !important;
    }
    
    /* File Uploader Container */
    div[data-testid="stFileUploader"] {
        border: 1px solid var(--border-color) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        background: var(--card-bg) !important;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05) !important;
        margin-bottom: 1rem !important;
    }
    
    /* Buttons Customization */
    div[data-testid="stButton"] button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s !important;
    }
    div[data-testid="stButton"] button[kind="primary"] {
        background-color: var(--primary) !important;
        border-color: var(--primary) !important;
        color: white !important;
    }
    div[data-testid="stButton"] button[kind="primary"]:hover {
        background-color: #4338ca !important;
        border-color: #4338ca !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 6px -1px rgba(79, 70, 229, 0.2), 0 2px 4px -1px rgba(79, 70, 229, 0.2);
    }
    div[data-testid="stButton"] button[kind="secondary"] {
        background-color: white !important;
        border: 1px solid var(--border-color) !important;
        color: var(--text-main) !important;
    }
    div[data-testid="stButton"] button[kind="secondary"]:hover {
        border-color: var(--primary) !important;
        color: var(--primary) !important;
        background-color: #f5f3ff !important;
    }
    
    /* Sidebar Layout Beautify */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b !important;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] .small-muted {
        color: #94a3b8 !important;
    }
    [data-testid="stSidebar"] .section-band {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-left: 4px solid #3b82f6 !important;
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] .badge {
        background: #1e293b !important;
        border-color: #334155 !important;
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #94a3b8 !important;
        font-weight: 600;
        font-size: 0.95rem;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button {
        min-height: 2.8rem;
        background: #f8fafc !important;
        border: 1px solid #475569 !important;
        color: #0f172a !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.2) !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button p,
    [data-testid="stSidebar"] div[data-testid="stButton"] button span {
        color: #0f172a !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button:hover:not(:disabled) {
        background: #e0e7ff !important;
        border-color: #818cf8 !important;
        color: #312e81 !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button:hover:not(:disabled) p,
    [data-testid="stSidebar"] div[data-testid="stButton"] button:hover:not(:disabled) span {
        color: #312e81 !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button:disabled {
        opacity: 1 !important;
        background: #1e293b !important;
        border-color: #334155 !important;
        color: #94a3b8 !important;
        box-shadow: none !important;
    }
    [data-testid="stSidebar"] div[data-testid="stButton"] button:disabled p,
    [data-testid="stSidebar"] div[data-testid="stButton"] button:disabled span {
        color: #94a3b8 !important;
    }

    @media (max-width: 900px) {
        .custom-metric-card {
            min-height: auto;
        }
        .custom-metric-value {
            font-size: 1.25rem;
        }
    }
    
    /* Chart Headers inside Columns */
    .chart-band {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text-main);
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
        padding-left: 0.5rem;
        border-left: 4px solid var(--primary);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _latest_nonempty(df: pd.DataFrame, preferred: Iterable[str]) -> pd.Series | None:
    if df.empty:
        return None
    working = df.copy()
    for col in preferred:
        if col in working.columns:
            working[col] = pd.to_numeric(working[col], errors="coerce")
    if "epoch" in working.columns:
        working["epoch"] = pd.to_numeric(working["epoch"], errors="coerce")
        working = working.sort_values("epoch")
    return working.iloc[-1]


def _best_row(df: pd.DataFrame, metric: str) -> pd.Series | None:
    if df.empty or metric not in df.columns:
        return _latest_nonempty(df, [])
    working = df.copy()
    working[metric] = pd.to_numeric(working[metric], errors="coerce")
    working = working.dropna(subset=[metric])
    if working.empty:
        return _latest_nonempty(df, [])
    return working.loc[working[metric].idxmax()]


def _fmt(value, digits: int = 4) -> str:
    try:
        if pd.isna(value):
            return "暂无"
        return f"{float(value):.{digits}f}"
    except Exception:
        return "暂无"


def _pct(value) -> str:
    try:
        if pd.isna(value):
            return "暂无"
        return f"{float(value) * 100:.2f}%"
    except Exception:
        return "暂无"


def _image(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info("当前没有读取到这张图。")


def _render_html(markup: str):
    clean_markup = textwrap.dedent(markup).strip()
    if hasattr(st, "html"):
        st.html(clean_markup)
    else:
        st.markdown(clean_markup, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_main_results() -> dict[str, pd.DataFrame]:
    return {
        "FakeAVCeleb": _safe_read_csv(OUTPUTS / "fakeavceleb" / "metrics.csv"),
        "FF++": _safe_read_csv(OUTPUTS / "ffplusplus" / "metrics.csv"),
        "CREMA-D": _safe_read_csv(OUTPUTS / "cremad" / "metrics.csv"),
        "LAV-DF": _safe_read_csv(OUTPUTS / "lavdf" / "metrics.csv"),
        "Ablation": _safe_read_csv(OUTPUTS / "ablation" / "fakeavceleb" / "ablation.csv"),
    }


@st.cache_data(show_spinner=False)
def load_avff_results() -> dict:
    path = AVFF_OUTPUTS / "results.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_resource(show_spinner=False)
def load_main_detector() -> tuple[AVDeepfakeDetector, str]:
    if not MAIN_CKPT.exists():
        raise FileNotFoundError(f"未找到主模型权重：{MAIN_CKPT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AVDeepfakeDetector(
        embed_dim=256,
        freeze_visual=True,
        num_classes=2,
        pretrained_visual=False,
    ).to(device)
    state_dict = torch.load(MAIN_CKPT, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device.type


def _blank_frame() -> torch.Tensor:
    image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    return video_transform(image)


def _sample_video_frames(
    video_path: Path,
    num_frames: int = NUM_FRAMES,
    fps: int = TARGET_FPS,
) -> tuple[torch.Tensor, list[np.ndarray], list[float]]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
        duration_frames = min(total_frames, int(num_frames / fps * src_fps) + 1)
        frame_indices = torch.linspace(0, max(duration_frames - 1, 0), num_frames).long().tolist()

        frames: list[torch.Tensor] = []
        preview_frames: list[np.ndarray] = []
        timestamps: list[float] = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                rgb = np.zeros((224, 224, 3), dtype=np.uint8)
                frames.append(_blank_frame())
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(video_transform(Image.fromarray(rgb)))
            preview_frames.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))
            timestamps.append(round(idx / max(src_fps, 1e-6), 2))

        while len(frames) < num_frames:
            frames.append(_blank_frame())
            preview_frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
            timestamps.append(0.0)
        return torch.stack(frames), preview_frames, timestamps
    finally:
        cap.release()


def _trim_waveform(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    max_samples = int(TARGET_SR * MAX_AUDIO_SECONDS)
    if sample_rate != TARGET_SR:
        import torchaudio

        waveform = torchaudio.transforms.Resample(sample_rate, TARGET_SR)(waveform)
    if waveform.shape[-1] > max_samples:
        waveform = waveform[..., :max_samples]
    return waveform.float()


def _extract_waveform(video_path: Path) -> tuple[torch.Tensor, str]:
    errors: list[str] = []

    try:
        waveform, _ = librosa.load(
            str(video_path),
            sr=TARGET_SR,
            mono=True,
            duration=MAX_AUDIO_SECONDS,
        )
        if waveform.size > 0:
            return torch.from_numpy(waveform).float().unsqueeze(0), "librosa"
        errors.append("librosa 返回空音频")
    except Exception as exc:
        errors.append(f"librosa: {exc}")

    try:
        import torchaudio

        waveform, sample_rate = torchaudio.load(str(video_path))
        waveform = _trim_waveform(waveform, sample_rate)
        if waveform.shape[-1] > 0:
            return waveform, "torchaudio"
        errors.append("torchaudio 返回空音频")
    except Exception as exc:
        errors.append(f"torchaudio: {exc}")

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            subprocess.run(
                [
                    ffmpeg_path,
                    "-i",
                    str(video_path),
                    "-ar",
                    str(TARGET_SR),
                    "-ac",
                    "1",
                    "-y",
                    str(wav_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            waveform, sample_rate = sf.read(str(wav_path))
            waveform = torch.from_numpy(np.asarray(waveform)).float()
            waveform = _trim_waveform(waveform, sample_rate)
            if waveform.shape[-1] > 0:
                return waveform, "ffmpeg"
            errors.append("ffmpeg 返回空音频")
        except Exception as exc:
            errors.append(f"ffmpeg: {exc}")
        finally:
            wav_path.unlink(missing_ok=True)
    else:
        errors.append("ffmpeg 未安装")

    detail = "；".join(errors[:3])
    raise RuntimeError(f"当前环境暂时无法解析这段视频的音频。{detail}")


def _save_uploaded_video(upload) -> Path:
    suffix = Path(upload.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(upload.getbuffer())
        return Path(tmp.name)


def _risk_level(prob_fake: float) -> tuple[str, str]:
    if prob_fake >= 0.8:
        return "高", "优先复核"
    if prob_fake >= 0.6:
        return "中高", "继续核查"
    if prob_fake >= 0.4:
        return "中", "结合上下文查看"
    return "较低", "暂不升级"


def _consistency_label(score: float) -> str:
    if score >= 0.66:
        return "自然"
    if score >= 0.42:
        return "轻微波动"
    if score >= 0.22:
        return "偏弱"
    return "明显偏弱"


def _confidence_text(prob_fake: float) -> str:
    distance = abs(prob_fake - 0.5)
    if distance >= 0.3:
        return "判定较稳定"
    if distance >= 0.15:
        return "判定较明确"
    return "判定接近边界"


def _issue_text(prob_fake: float, consistency_score: float) -> str:
    if prob_fake >= 0.8 and consistency_score < 0.22:
        return "声音与表情协同明显偏弱，整体可疑信号较强。"
    if prob_fake >= 0.8:
        return "整体可疑分数较高，建议优先核查来源与生成痕迹。"
    if prob_fake >= 0.6 and consistency_score < 0.34:
        return "音画配合出现波动，同时系统检测到较明显异常。"
    if prob_fake >= 0.6:
        return "系统捕捉到一定异常信号，建议继续核查。"
    if consistency_score < 0.22:
        return "真假概率未明显升高，但音画协同偏弱，建议补看上下文片段。"
    return "当前片段中的声音与表情配合较自然，未见明显异常。"


def _signal_level(score: float) -> str:
    if score >= 0.72:
        return "稳定"
    if score >= 0.52:
        return "轻微波动"
    if score >= 0.3:
        return "存在异常"
    return "明显异常"


def _consistency_signal_level(score: float) -> str:
    if score >= 0.66:
        return "稳定"
    if score >= 0.42:
        return "轻微波动"
    if score >= 0.22:
        return "存在异常"
    return "明显异常"


def _normalize_score(value: float, center: float = 0.5, scale: float = 0.5) -> float:
    score = 0.5 + (value - center) / max(scale, 1e-6) * 0.5
    return float(max(0.0, min(1.0, score)))


def _build_waveform_preview(waveform: torch.Tensor, points: int = 320) -> tuple[list[float], list[float]]:
    audio = waveform.squeeze(0).cpu().numpy()
    if audio.size == 0:
        return [], []
    total_seconds = audio.size / TARGET_SR
    sample_count = min(points, audio.size)
    src_x = np.linspace(0.0, total_seconds, audio.size, dtype=np.float32)
    dst_x = np.linspace(0.0, total_seconds, sample_count, dtype=np.float32)
    preview = np.interp(dst_x, src_x, audio).astype(np.float32)
    return dst_x.tolist(), preview.tolist()


def _build_mel_image(mel: torch.Tensor) -> np.ndarray:
    mel_array = mel.squeeze(0).cpu().numpy()
    mel_array = np.flipud(mel_array)
    mel_min = float(mel_array.min())
    mel_max = float(mel_array.max())
    if mel_max - mel_min < 1e-6:
        normalized = np.zeros_like(mel_array, dtype=np.uint8)
    else:
        normalized = ((mel_array - mel_min) / (mel_max - mel_min) * 255.0).clip(0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    width = max(360, min(720, colored.shape[1] * 3))
    return cv2.resize(colored, (width, 220), interpolation=cv2.INTER_LINEAR)


def _safe_export_stem(name: str) -> str:
    stem = Path(name).stem or "emosync_detection"
    stem = re.sub(r"[^\w\-]+", "_", stem, flags=re.UNICODE).strip("_")
    return stem or "emosync_detection"


def _png_bytes(image_array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image_array).save(buffer, format="PNG")
    return buffer.getvalue()


def _serializable_result(result: dict[str, object]) -> dict[str, object]:
    exported = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "keyframes",
            "mel_image",
        }
    }
    return exported


def _report_badge_html(text: str, prefix: str | None = None) -> str:
    label = f"{prefix} {text}" if prefix else text
    tone = _badge_tone(text)
    return f'<span class="badge {tone}">{html.escape(str(label))}</span>'


def _report_metric_html(label: str, value: str, tone_text: str | None = None) -> str:
    badge = _report_badge_html(tone_text) if tone_text else ""
    return (
        '<div class="metric">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div>'
        f'{badge}'
        "</div>"
    )


def _report_signal_card_html(title: str, state: str, text: str) -> str:
    return (
        '<div class="signal-card">'
        f'<div class="signal-head"><strong>{html.escape(title)}</strong>{_report_badge_html(state)}</div>'
        f'<div class="signal-copy">{html.escape(text)}</div>'
        "</div>"
    )


def _report_focus_card_html(item: dict[str, object]) -> str:
    return (
        '<div class="focus-card">'
        f'<div class="focus-head"><strong>{html.escape(str(item.get("时间段", "")))}</strong>{_report_badge_html(str(item.get("状态", "")))}</div>'
        f'<div class="focus-copy">{html.escape(str(item.get("说明", "")))}</div>'
        "</div>"
    )


def _build_report_html(source_name: str, result: dict[str, object], keyframe_refs: list[tuple[str, float]]) -> str:
    timeline = result.get("timeline", [])
    top_segments = sorted(timeline, key=lambda item: float(item.get("关注度", 0.0)), reverse=True)[:3]
    has_mel_image = result.get("mel_image") is not None
    timeline_rows = "".join(
        (
            "<tr>"
            f"<td>{html.escape(str(item.get('时间段', '')))}</td>"
            f"<td>{html.escape(str(item.get('状态', '')))}</td>"
            f"<td>{float(item.get('关注度', 0.0)):.4f}</td>"
            f"<td>{float(item.get('片段概率', 0.0)):.4f}</td>"
            f"<td>{float(item.get('片段协同', 0.0)):.4f}</td>"
            f"<td>{html.escape(str(item.get('说明', '')))}</td>"
            "</tr>"
        )
        for item in timeline
    )
    focus_cards = "".join(_report_focus_card_html(item) for item in top_segments)
    keyframe_cards = "".join(
        (
            "<figure>"
            f"<img src='{html.escape(path)}' alt='关键帧 {idx + 1}'>"
            f"<figcaption>{timestamp:.2f}s</figcaption>"
            "</figure>"
        )
        for idx, (path, timestamp) in enumerate(keyframe_refs)
    )
    if not keyframe_cards:
        keyframe_cards = '<div class="empty">当前没有可查看的关键帧。</div>'
    if not focus_cards:
        focus_cards = '<div class="empty">当前没有生成回看重点。</div>'

    metrics_html = "".join(
        [
            _report_metric_html("疑似概率", str(result.get("probability", ""))),
            _report_metric_html("风险提示", str(result.get("risk", "")), str(result.get("risk", ""))),
            _report_metric_html("音画一致性", str(result.get("consistency", "")), str(result.get("consistency", ""))),
            _report_metric_html("建议动作", str(result.get("action", ""))),
        ]
    )
    signal_cards = "".join(
        [
            _report_signal_card_html("声音线索", str(result.get("audio_label", "")), str(result.get("audio_text", ""))),
            _report_signal_card_html("画面线索", str(result.get("visual_label", "")), str(result.get("visual_text", ""))),
            _report_signal_card_html("协同线索", str(result.get("consistency", "")), str(result.get("sync_text", ""))),
        ]
    )

    bundle_links = [
        '<a class="file-link" href="检测结果.json">检测结果.json</a>',
        '<a class="file-link" href="audio/waveform.csv">audio/waveform.csv</a>',
    ]
    if timeline_rows:
        bundle_links.append('<a class="file-link" href="timeline/attention_timeline.csv">timeline/attention_timeline.csv</a>')
    bundle_links_html = "".join(bundle_links)

    mel_block = (
        """
        <div class="asset-card">
          <img src="assets/mel_spectrogram.png" alt="声音频谱">
          <div class="asset-title">声音频谱</div>
          <div class="asset-copy">频谱图已随报告一起导出，可直接对照当前结论查看。</div>
        </div>
"""
        if has_mel_image
        else
        """
        <div class="asset-card">
          <div class="asset-title">声音频谱</div>
          <div class="empty">当前没有读取到声音频谱图。</div>
        </div>
"""
    )

    timeline_block = ""
    if timeline_rows:
        timeline_block = f"""
  <div class="section">
    <div class="section-head">
      <h2>完整时间轴</h2>
      <div class="section-copy">覆盖前 {float(result.get("analyzed_duration", 0.0)):.1f} 秒，可继续查看每段的关注度与说明。</div>
    </div>
    <table>
      <thead><tr><th>时间段</th><th>状态</th><th>关注度</th><th>片段概率</th><th>片段协同</th><th>说明</th></tr></thead>
      <tbody>{timeline_rows}</tbody>
    </table>
  </div>
"""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>EmoSync 检测结果</title>
  <style>
    :root {{
      --ink: #18212f;
      --muted: #5f6c7b;
      --line: #d8dee8;
      --panel: #f8fafc;
      --good-bg: #eef8f1;
      --good-line: #c9e5d2;
      --good-text: #16794c;
      --warn-bg: #fff7ea;
      --warn-line: #ecd7ab;
      --warn-text: #9a5b00;
      --high-bg: #fff1ef;
      --high-line: #efc5be;
      --high-text: #b6402a;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: #f4f7fb;
      color: var(--ink);
      font-family: Arial, 'Microsoft YaHei', sans-serif;
      line-height: 1.6;
    }}
    .page {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 22px 36px 22px;
    }}
    h1, h2, h3, p {{ margin: 0; }}
    .hero, .section {{
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px 20px;
      margin-bottom: 16px;
    }}
    .eyebrow {{
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 6px;
    }}
    .hero-title {{
      font-size: 30px;
      font-weight: 700;
      margin-bottom: 10px;
    }}
    .hero-copy {{
      color: var(--muted);
      margin-bottom: 12px;
    }}
    .hero-meta {{
      color: var(--muted);
      font-size: 14px;
      margin-top: 8px;
    }}
    .badge-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }}
    .badge {{
      display: inline-block;
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 12px;
      border: 1px solid var(--line);
      background: white;
      color: var(--ink);
    }}
    .badge-high {{
      background: var(--high-bg);
      border-color: var(--high-line);
      color: var(--high-text);
    }}
    .badge-warn {{
      background: var(--warn-bg);
      border-color: var(--warn-line);
      color: var(--warn-text);
    }}
    .badge-good {{
      background: var(--good-bg);
      border-color: var(--good-line);
      color: var(--good-text);
    }}
    .badge-neutral {{
      color: var(--muted);
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }}
    .metric {{
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px 16px;
      min-height: 114px;
    }}
    .metric-label {{
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 6px;
    }}
    .metric-value {{
      font-size: 26px;
      font-weight: 700;
      line-height: 1.25;
      margin-bottom: 10px;
      word-break: break-word;
    }}
    .section-head {{
      margin-bottom: 14px;
    }}
    .section-head h2 {{
      font-size: 20px;
      margin-bottom: 4px;
    }}
    .section-copy {{
      color: var(--muted);
      font-size: 14px;
    }}
    .signal-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }}
    .signal-card, .focus-card, .asset-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px 15px;
    }}
    .signal-head, .focus-head {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 8px;
    }}
    .signal-copy, .focus-copy {{
      color: var(--muted);
      font-size: 14px;
    }}
    .evidence-grid {{
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 16px;
      align-items: start;
    }}
    .asset-card img {{
      width: 100%;
      border-radius: 8px;
      border: 1px solid var(--line);
      display: block;
      margin-bottom: 10px;
    }}
    .asset-title {{
      font-size: 15px;
      font-weight: 600;
      margin-bottom: 4px;
    }}
    .asset-copy {{
      color: var(--muted);
      font-size: 14px;
    }}
    .link-list {{
      display: grid;
      gap: 8px;
      margin-top: 14px;
    }}
    .file-link {{
      display: block;
      color: var(--ink);
      text-decoration: none;
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .file-link:hover {{
      background: var(--panel);
    }}
    .focus-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }}
    .frames {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    figure {{
      margin: 0;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
    }}
    figure img {{
      width: 100%;
      border-radius: 6px;
      border: 1px solid var(--line);
      display: block;
    }}
    figcaption {{
      font-size: 12px;
      color: var(--muted);
      margin-top: 6px;
    }}
    .empty {{
      color: var(--muted);
      font-size: 14px;
      background: var(--panel);
      border: 1px dashed var(--line);
      border-radius: 8px;
      padding: 16px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
    }}
    th, td {{
      border: 1px solid var(--line);
      padding: 9px 10px;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
    }}
    th {{
      background: var(--panel);
    }}
    .small {{
      color: var(--muted);
      font-size: 13px;
    }}
    @media (max-width: 980px) {{
      .metric-grid, .signal-grid, .focus-grid, .frames, .evidence-grid {{
        grid-template-columns: 1fr 1fr;
      }}
    }}
    @media (max-width: 720px) {{
      .page {{
        padding: 18px 14px 28px 14px;
      }}
      .metric-grid, .signal-grid, .focus-grid, .frames, .evidence-grid {{
        grid-template-columns: 1fr;
      }}
      .hero-title {{
        font-size: 24px;
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="hero">
      <div class="eyebrow">EmoSync 检测结果</div>
      <div class="hero-title">{html.escape(str(result.get("summary", "")))}</div>
      <div class="hero-copy">{html.escape(str(result.get("issue", "")))}</div>
      <div class="hero-meta">检测对象：{html.escape(source_name)}</div>
      <div class="badge-row">
        {_report_badge_html(str(result.get("risk", "")), "风险")}
        {_report_badge_html(str(result.get("consistency", "")), "音画")}
        {_report_badge_html(str(result.get("confidence", "")), "判定")}
      </div>
    </div>

    <div class="metric-grid">
      {metrics_html}
    </div>

    <div class="section">
      <div class="section-head">
        <h2>线索解释</h2>
        <div class="section-copy">从声音、画面和两者配合三个方向查看本次结果。</div>
      </div>
      <div class="signal-grid">
        {signal_cards}
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <h2>证据摘要</h2>
        <div class="section-copy">关键帧、声音频谱和附带文件可一起配合查看。</div>
      </div>
      <div class="evidence-grid">
        {mel_block}
        <div class="asset-card">
          <div class="asset-title">附带文件</div>
          <div class="asset-copy">导出包内同时保留结构化结果、波形摘要和时间轴明细。</div>
          <div class="link-list">
            {bundle_links_html}
          </div>
        </div>
      </div>
    </div>

    <div class="section">
      <div class="section-head">
        <h2>关键帧</h2>
        <div class="section-copy">按时间顺序抽取的代表性画面。</div>
      </div>
      <div class="frames">{keyframe_cards}</div>
    </div>

    <div class="section">
      <div class="section-head">
        <h2>优先回看片段</h2>
        <div class="section-copy">以下片段更值得先看，时间轴覆盖前 {float(result.get("analyzed_duration", 0.0)):.1f} 秒。</div>
      </div>
      <div class="focus-grid">{focus_cards}</div>
    </div>
{timeline_block}
  </div>
</body>
</html>
"""


def _build_export_bundle(source_name: str, result: dict[str, object]) -> bytes:
    bundle = io.BytesIO()
    serializable = _serializable_result(result)
    keyframes = result.get("keyframes", [])
    keyframe_timestamps = result.get("keyframe_timestamps", [])

    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("检测结果.json", json.dumps(serializable, ensure_ascii=False, indent=2).encode("utf-8"))

        waveform_df = pd.DataFrame(
            {
                "时间(s)": result.get("waveform_times", []),
                "振幅": result.get("waveform_preview", []),
            }
        )
        zf.writestr("audio/waveform.csv", waveform_df.to_csv(index=False).encode("utf-8"))

        timeline_df = pd.DataFrame(result.get("timeline", []))
        if not timeline_df.empty:
            zf.writestr("timeline/attention_timeline.csv", timeline_df.to_csv(index=False).encode("utf-8"))

        if result.get("mel_image") is not None:
            zf.writestr("assets/mel_spectrogram.png", _png_bytes(result["mel_image"]))

        keyframe_refs: list[tuple[str, float]] = []
        for idx, frame in enumerate(keyframes):
            timestamp = float(keyframe_timestamps[idx]) if idx < len(keyframe_timestamps) else 0.0
            path = f"assets/keyframes/frame_{idx + 1:02d}_{timestamp:.2f}s.png"
            zf.writestr(path, _png_bytes(frame))
            keyframe_refs.append((path, timestamp))

        report_html = _build_report_html(source_name, result, keyframe_refs)
        zf.writestr("检测结果.html", report_html.encode("utf-8"))

    return bundle.getvalue()


def _video_duration(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    try:
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            return 0.0
        return max(0.0, frame_count / fps)
    finally:
        cap.release()


def _sample_segment_frames(
    video_path: Path,
    start_time: float,
    end_time: float,
    num_frames: int = NUM_FRAMES,
) -> tuple[torch.Tensor, list[np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS)
        start_idx = max(0, int(start_time * src_fps))
        end_idx = max(start_idx + 1, int(end_time * src_fps))
        frame_indices = np.linspace(start_idx, end_idx - 1, num_frames, dtype=int).tolist()

        frames: list[torch.Tensor] = []
        previews: list[np.ndarray] = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                rgb = np.zeros((224, 224, 3), dtype=np.uint8)
                frames.append(_blank_frame())
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(video_transform(Image.fromarray(rgb)))
            previews.append(cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA))

        while len(frames) < num_frames:
            frames.append(_blank_frame())
            previews.append(np.zeros((224, 224, 3), dtype=np.uint8))
        return torch.stack(frames), previews
    finally:
        cap.release()


def _frame_motion_score(preview_frames: list[np.ndarray]) -> float:
    if len(preview_frames) < 2:
        return 0.0
    diffs = []
    for prev, curr in zip(preview_frames[:-1], preview_frames[1:]):
        prev_gray = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_RGB2GRAY)
        diff = np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)).mean() / 255.0
        diffs.append(diff)
    if not diffs:
        return 0.0
    return float(max(0.0, min(1.0, np.mean(diffs) * 4.0)))


def _audio_activity_score(waveform: torch.Tensor) -> float:
    audio = waveform.squeeze(0).cpu().numpy()
    if audio.size == 0:
        return 0.0
    window = max(1600, min(audio.size, 6400))
    step = max(window // 2, 1)
    values = []
    for start in range(0, max(audio.size - window + 1, 1), step):
        chunk = audio[start:start + window]
        if chunk.size == 0:
            continue
        values.append(float(np.sqrt(np.mean(np.square(chunk)) + 1e-8)))
    if not values:
        values = [float(np.sqrt(np.mean(np.square(audio)) + 1e-8))]
    activity = np.mean(values) + np.std(values)
    return float(max(0.0, min(1.0, activity * 6.0)))


def _segment_attention_label(score: float) -> str:
    if score >= 0.72:
        return "优先回看"
    if score >= 0.56:
        return "建议回看"
    if score >= 0.38:
        return "可留意"
    return "相对平稳"


def _segment_attention_reason(probability: float, consistency_score: float, motion_score: float) -> str:
    if probability >= 0.75 and consistency_score < 0.30:
        return "可疑概率偏高，且音画协同明显偏弱。"
    if probability >= 0.65:
        return "这段片段的异常信号相对集中。"
    if consistency_score < 0.22:
        return "这段片段的音画配合波动更明显。"
    if motion_score >= 0.45:
        return "画面变化较快，适合优先回看。"
    return "建议结合前后片段一起查看。"


def _explain_signals(
    probability: float,
    audio_score: float,
    visual_score: float,
    consistency_score: float,
) -> tuple[str, str, str, str]:
    audio_label = _signal_level(audio_score)
    visual_label = _signal_level(visual_score)
    consistency_label = _consistency_signal_level(consistency_score)

    audio_text = {
        "稳定": "声音情绪起伏和说话节奏整体自然，没有明显突变。",
        "轻微波动": "声音线索整体可用，但局部起伏存在轻微波动。",
        "存在异常": "声音强弱和节奏变化出现可疑波动，需要结合画面继续判断。",
        "明显异常": "声音线索异常较明显，情绪起伏或说话节奏存在强烈不自然感。",
    }[audio_label]

    visual_text = {
        "稳定": "画面中的表情变化和说话动作整体连贯。",
        "轻微波动": "表情和口型大体自然，但局部衔接略有波动。",
        "存在异常": "面部表情或说话动作存在一定不连贯现象。",
        "明显异常": "画面表情与说话动作异常较明显，连贯性较差。",
    }[visual_label]

    sync_text = {
        "稳定": "声音和表情配合自然，协同关系较完整。",
        "轻微波动": "音画配合基本成立，但局部节奏不够稳定。",
        "存在异常": "音画之间出现不够协调的迹象，需要谨慎看待。",
        "明显异常": "声音与表情之间存在明显错位或协同不足。",
    }[consistency_label]

    if probability >= 0.8:
        summary = "整体可疑信号较强，建议优先复核。"
    elif probability >= 0.6:
        summary = "系统检测到较明显异常，建议结合来源和上下文继续核查。"
    elif probability >= 0.4:
        summary = "当前结果接近边界，更适合结合完整片段一起判断。"
    else:
        summary = "当前片段整体较自然，未见明显高风险信号。"

    return summary, audio_text, visual_text, sync_text


def _record_detection(upload, result: dict[str, object]):
    counter = int(st.session_state.get("emosync_detection_counter", 0)) + 1
    st.session_state["emosync_detection_counter"] = counter
    record_id = f"detect_{counter:03d}"

    history = st.session_state.setdefault("emosync_detection_history", [])
    history.insert(
        0,
        {
            "record_id": record_id,
            "编号": counter,
            "文件": upload.name,
            "疑似概率": result["probability"],
            "风险提示": result["risk"],
            "音频线索": result["audio_label"],
            "画面线索": result["visual_label"],
            "音画一致性": result["consistency"],
        },
    )
    st.session_state["emosync_detection_history"] = history[:8]

    timeline = list(result.get("timeline", []))
    top_segments = sorted(timeline, key=lambda item: float(item.get("关注度", 0.0)), reverse=True)[:2]
    compare_records = st.session_state.setdefault("emosync_compare_records", [])
    compare_records.insert(
        0,
        {
            "record_id": record_id,
            "编号": counter,
            "标签": f"检测 {counter:02d}",
            "文件": upload.name,
            "疑似概率": result["probability"],
            "疑似概率值": float(result["probability_value"]),
            "风险提示": result["risk"],
            "音频线索": result["audio_label"],
            "画面线索": result["visual_label"],
            "音画一致性": result["consistency"],
            "声音分": float(result["audio_score"]),
            "画面分": float(result["visual_score"]),
            "协同分": float(result["consistency_score"]),
            "判读摘要": str(result["summary"]),
            "补充说明": str(result["issue"]),
            "建议动作": str(result["action"]),
            "封面帧": result.get("keyframes", [None])[0] if result.get("keyframes") else None,
            "时间轴重点": top_segments,
        },
    )
    st.session_state["emosync_compare_records"] = compare_records[:8]


def _history_rows_from_compare_records(records: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for record in records[:8]:
        rows.append(
            {
                "record_id": record["record_id"],
                "编号": record["编号"],
                "文件": record["文件"],
                "疑似概率": record["疑似概率"],
                "风险提示": record["风险提示"],
                "音频线索": record["音频线索"],
                "画面线索": record["画面线索"],
                "音画一致性": record["音画一致性"],
            }
        )
    return rows


def _delete_compare_records(record_ids: list[str]):
    remaining = [
        record
        for record in st.session_state.get("emosync_compare_records", [])
        if record.get("record_id") not in set(record_ids)
    ]
    st.session_state["emosync_compare_records"] = remaining
    st.session_state["emosync_detection_history"] = _history_rows_from_compare_records(remaining)


def _clear_compare_records():
    st.session_state["emosync_compare_records"] = []
    st.session_state["emosync_detection_history"] = []


def _reset_detection_state(clear_upload: bool = False):
    for key in ["emosync_detection_result", "emosync_detection_error", "emosync_upload_token"]:
        st.session_state.pop(key, None)
    if clear_upload:
        st.session_state.pop("emosync_upload_file", None)


def _analyze_window(
    model: AVDeepfakeDetector,
    frames: torch.Tensor,
    mel: torch.Tensor,
) -> dict[str, float]:
    visual_tokens = model.visual_enc(frames)
    audio_tokens = model.audio_enc(mel)
    av_tokens = model.av_cross_attn(visual_tokens, audio_tokens)
    va_tokens = model.va_cross_attn(audio_tokens, visual_tokens)
    pooled = torch.cat([av_tokens.mean(dim=1), va_tokens.mean(dim=1)], dim=-1)
    logits = model.classifier(pooled)
    probability = torch.softmax(logits, dim=1)[0, 1].item()
    audio_alignment = F.cosine_similarity(
        F.normalize(audio_tokens.mean(dim=1), dim=-1),
        F.normalize(va_tokens.mean(dim=1), dim=-1),
        dim=-1,
    )[0].item()
    visual_alignment = F.cosine_similarity(
        F.normalize(visual_tokens.mean(dim=1), dim=-1),
        F.normalize(av_tokens.mean(dim=1), dim=-1),
        dim=-1,
    )[0].item()
    consistency_score = _consistency_score(
        probability,
        visual_tokens,
        audio_tokens,
        av_tokens,
        va_tokens,
    )
    return {
        "probability": probability,
        "audio_alignment": audio_alignment,
        "visual_alignment": visual_alignment,
        "consistency_score": consistency_score,
    }


def _consistency_score(
    probability: float,
    visual_tokens: torch.Tensor,
    audio_tokens: torch.Tensor,
    av_tokens: torch.Tensor,
    va_tokens: torch.Tensor,
) -> float:
    visual_mean = F.normalize(visual_tokens.mean(dim=1), dim=-1)
    audio_mean = F.normalize(audio_tokens.mean(dim=1), dim=-1)
    av_mean = F.normalize(av_tokens.mean(dim=1), dim=-1)
    va_mean = F.normalize(va_tokens.mean(dim=1), dim=-1)

    raw_alignment = F.cosine_similarity(visual_mean, audio_mean, dim=-1)[0].item()
    fused_alignment = (
        F.cosine_similarity(visual_mean, av_mean, dim=-1)[0].item()
        + F.cosine_similarity(audio_mean, va_mean, dim=-1)[0].item()
    ) / 2.0

    # 一致性应主要反映跨模态关系，不能被真假概率本身过度牵引。
    # 只在假概率较高时加入温和惩罚，让“偏弱”更依赖真实的音画错位证据。
    fake_penalty = max(0.0, probability - 0.55) * 0.25
    combined = 0.64 + raw_alignment * 0.14 + fused_alignment * 0.18 - fake_penalty
    return float(max(0.0, min(1.0, combined)))


def _build_attention_timeline(
    video_path: Path,
    waveform: torch.Tensor,
    model: AVDeepfakeDetector,
    device: torch.device,
) -> tuple[list[dict[str, object]], float]:
    video_duration = _video_duration(video_path)
    audio_duration = waveform.shape[-1] / TARGET_SR
    analyzed_duration = max(0.0, min(video_duration, audio_duration, MAX_AUDIO_SECONDS))
    if analyzed_duration <= 0.2:
        return [], analyzed_duration

    segment_count = int(max(3, min(6, np.ceil(analyzed_duration / 2.0))))
    window_seconds = min(2.0, max(0.8, analyzed_duration / max(segment_count, 1)))
    if analyzed_duration <= window_seconds:
        start_points = [0.0]
    else:
        start_points = np.linspace(0.0, analyzed_duration - window_seconds, segment_count).tolist()

    timeline: list[dict[str, object]] = []
    with torch.inference_mode():
        for idx, start_time in enumerate(start_points, start=1):
            end_time = min(analyzed_duration, start_time + window_seconds)
            segment_waveform = waveform[..., int(start_time * TARGET_SR):int(end_time * TARGET_SR)]
            if segment_waveform.shape[-1] < 400:
                continue

            segment_frames, preview_frames = _sample_segment_frames(video_path, start_time, end_time)
            segment_mel = extract_mel(segment_waveform).unsqueeze(0).to(device)
            segment_frames = segment_frames.unsqueeze(0).to(device)
            local = _analyze_window(model, segment_frames, segment_mel)
            motion_score = _frame_motion_score(preview_frames)
            audio_activity = _audio_activity_score(segment_waveform)
            attention_score = float(
                max(
                    0.0,
                    min(
                        1.0,
                        0.42 * local["probability"]
                        + 0.33 * (1.0 - local["consistency_score"])
                        + 0.15 * motion_score
                        + 0.10 * audio_activity,
                    ),
                )
            )
            label = _segment_attention_label(attention_score)
            timeline.append(
                {
                    "序号": idx,
                    "时间段": f"{start_time:.1f}s - {end_time:.1f}s",
                    "中心点": round((start_time + end_time) / 2.0, 2),
                    "关注度": round(attention_score, 4),
                    "状态": label,
                    "片段概率": round(local["probability"], 4),
                    "片段协同": round(local["consistency_score"], 4),
                    "说明": _segment_attention_reason(
                        local["probability"],
                        local["consistency_score"],
                        motion_score,
                    ),
                }
            )
    return timeline, analyzed_duration


def run_detection(upload) -> dict[str, object]:
    video_path = _save_uploaded_video(upload)
    try:
        frame_tensor, keyframes, keyframe_timestamps = _sample_video_frames(video_path)
        frames = frame_tensor.unsqueeze(0)
        waveform, audio_backend = _extract_waveform(video_path)
        mel = extract_mel(waveform).unsqueeze(0)
        waveform_times, waveform_preview = _build_waveform_preview(waveform)
        mel_image = _build_mel_image(mel.squeeze(0))

        model, device_name = load_main_detector()
        device = next(model.parameters()).device
        frames = frames.to(device)
        mel = mel.to(device)

        with torch.inference_mode():
            analysis = _analyze_window(model, frames, mel)
        probability = analysis["probability"]
        audio_alignment = analysis["audio_alignment"]
        visual_alignment = analysis["visual_alignment"]
        consistency_score = analysis["consistency_score"]
        timeline, analyzed_duration = _build_attention_timeline(
            video_path,
            waveform,
            model,
            device,
        )

        risk, action = _risk_level(probability)
        consistency = _consistency_label(consistency_score)
        audio_score = _normalize_score((1.0 - probability) * 0.35 + visual_alignment * 0.65)
        visual_score = _normalize_score((1.0 - probability) * 0.35 + audio_alignment * 0.65)
        summary, audio_text, visual_text, sync_text = _explain_signals(
            probability,
            audio_score,
            visual_score,
            consistency_score,
        )
        return {
            "source_name": upload.name,
            "risk": risk,
            "probability": f"{probability * 100:.2f}%",
            "probability_value": probability,
            "consistency": consistency,
            "consistency_score": consistency_score,
            "audio_score": audio_score,
            "visual_score": visual_score,
            "audio_label": _signal_level(audio_score),
            "visual_label": _signal_level(visual_score),
            "action": action,
            "issue": _issue_text(probability, consistency_score),
            "summary": summary,
            "audio_text": audio_text,
            "visual_text": visual_text,
            "sync_text": sync_text,
            "confidence": _confidence_text(probability),
            "keyframes": keyframes,
            "keyframe_timestamps": keyframe_timestamps,
            "waveform_times": waveform_times,
            "waveform_preview": waveform_preview,
            "mel_image": mel_image,
            "timeline": timeline,
            "analyzed_duration": analyzed_duration,
            "audio_backend": audio_backend,
            "device": device_name,
        }
    finally:
        video_path.unlink(missing_ok=True)


def metric_card(label: str, value: str, help_text: str | None = None):
    border_color = "var(--primary)"
    bg_gradient = "linear-gradient(135deg, #ffffff 0%, #f8fafc 100%)"
    
    val_str = str(value).strip()
    lbl_str = str(label).strip()
    
    is_high = False
    is_warn = False
    is_good = False
    
    if val_str in {"高", "明显异常", "明显偏弱", "优先复核", "高风险"}:
        is_high = True
    elif val_str in {"中高", "中", "偏弱", "存在异常", "继续核查", "结合上下文查看", "轻微波动", "中风险"}:
        is_warn = True
    elif val_str in {"较低", "稳定", "自然", "相对平稳", "暂不升级", "低风险"}:
        is_good = True
        
    if "%" in val_str:
        try:
            num = float(val_str.replace("%", "").strip())
            if num >= 80.0:
                is_high = True
            elif num >= 40.0:
                is_warn = True
            else:
                is_good = True
        except ValueError:
            pass
            
    try:
        num = float(val_str)
        if lbl_str in {"主场景 AUC", "主场景 AP", "情绪先验 Macro-F1", "CREMA-D Macro-F1", "核心指标", "Macro-F1", "准确率", "AP", "AUC"}:
            if num >= 0.90:
                is_good = True
            elif num >= 0.70:
                is_warn = True
            else:
                is_high = True
        elif lbl_str in {"主场景 EER", "EER"}:
            if num <= 0.10:
                is_good = True
            elif num <= 0.25:
                is_warn = True
            else:
                is_high = True
    except ValueError:
        pass

    if is_high:
        border_color = "var(--danger)"
        bg_gradient = "linear-gradient(135deg, #ffffff 0%, #fdf2f2 100%)"
    elif is_warn:
        border_color = "var(--warning)"
        bg_gradient = "linear-gradient(135deg, #ffffff 0%, #fffbeb 100%)"
    elif is_good:
        border_color = "var(--success)"
        bg_gradient = "linear-gradient(135deg, #ffffff 0%, #ecfdf5 100%)"

    escaped_label = html.escape(lbl_str)
    escaped_value = html.escape(val_str)
    help_html = f'<span class="metric-help" title="{html.escape(str(help_text))}">ⓘ</span>' if help_text else ""
    _render_html(
        (
            f'<div class="custom-metric-card" style="border-left: 4px solid {border_color}; background: {bg_gradient};">'
            f'<div class="custom-metric-header"><span class="custom-metric-label">{escaped_label}</span>{help_html}</div>'
            f'<div class="custom-metric-value">{escaped_value}</div>'
            "</div>"
        )
    )


def _badge_tone(text: str) -> str:
    value = str(text)
    if value in {"高", "明显异常", "明显偏弱", "优先回看"}:
        return "badge-high"
    if value in {"中高", "中", "偏弱", "存在异常", "建议回看", "轻微波动", "可留意"}:
        return "badge-warn"
    if value in {"较低", "稳定", "自然", "相对平稳"}:
        return "badge-good"
    return "badge-neutral"


def _badge_html(text: str, prefix: str | None = None) -> str:
    label = f"{prefix} {text}" if prefix else text
    return f'<span class="badge {_badge_tone(text)}">{html.escape(str(label))}</span>'


def _history_card_html(row: dict[str, object]) -> str:
    return f"""
    <div class="result-card">
        <div class="result-card-title">检测 {html.escape(str(row.get("编号", ""))).zfill(2)}</div>
        <div class="result-card-file">{html.escape(str(row.get("文件", "")))}</div>
        <div class="result-card-grid">
            <div class="label">风险提示</div><div>{_badge_html(str(row.get("风险提示", "")))}</div>
            <div class="label">疑似概率</div><div>{html.escape(str(row.get("疑似概率", "暂无")))}</div>
        </div>
        <div class="badge-row">
            {_badge_html(str(row.get("音频线索", "")), "声音")}
            {_badge_html(str(row.get("画面线索", "")), "画面")}
            {_badge_html(str(row.get("音画一致性", "")), "音画")}
        </div>
    </div>
    """


def _compare_overview_card_html(record: dict[str, object]) -> str:
    return f"""
    <div class="result-card">
        <div class="result-card-title">{html.escape(str(record.get("标签", "")))}</div>
        <div class="result-card-file">{html.escape(str(record.get("文件", "")))}</div>
        <div class="result-card-grid">
            <div class="label">风险提示</div><div>{_badge_html(str(record.get("风险提示", "")))}</div>
            <div class="label">疑似概率</div><div>{html.escape(str(record.get("疑似概率", "暂无")))}</div>
            <div class="label">音画一致性</div><div>{_badge_html(str(record.get("音画一致性", "")))}</div>
        </div>
        <div class="badge-row">
            {_badge_html(str(record.get("音频线索", "")), "声音")}
            {_badge_html(str(record.get("画面线索", "")), "画面")}
        </div>
    </div>
    """


def _focus_item_html(item: dict[str, object]) -> str:
    return f"""
    <div class="focus-item">
        <div class="focus-item-top">
            <strong>{html.escape(str(item.get("时间段", "")))}</strong>
            {_badge_html(str(item.get("状态", "")))}
        </div>
        <div class="small-muted">{html.escape(str(item.get("说明", "")))}</div>
    </div>
    """


def _render_history_cards(history: list[dict[str, object]]):
    for start in range(0, len(history), 2):
        cols = st.columns(2)
        for col, row in zip(cols, history[start:start + 2]):
            with col:
                _render_html(_history_card_html(row))


def _render_compare_overview_cards(records: list[dict[str, object]]):
    for start in range(0, len(records), 3):
        cols = st.columns(3)
        for col, record in zip(cols, records[start:start + 3]):
            with col:
                _render_html(_compare_overview_card_html(record))


def _insight_card_html(
    title: str,
    value: str,
    copy: str | None = None,
    badges: list[object] | None = None,
) -> str:
    badge_html = ""
    if badges:
        bits = []
        for badge in badges:
            if isinstance(badge, tuple) and len(badge) == 2:
                bits.append(_badge_html(str(badge[1]), str(badge[0])))
            else:
                bits.append(_badge_html(str(badge)))
        badge_html = f'<div class="badge-row">{"".join(bits)}</div>'
    copy_html = f'<div class="insight-card-copy">{html.escape(str(copy))}</div>' if copy else ""
    return f"""
    <div class="insight-card">
        <div class="insight-card-title">{html.escape(str(title))}</div>
        <div class="insight-card-value">{html.escape(str(value))}</div>
        {copy_html}
        {badge_html}
    </div>
    """


def _render_insight_cards(cards: list[dict[str, object]], columns: int = 3):
    for start in range(0, len(cards), columns):
        cols = st.columns(columns)
        for col, card in zip(cols, cards[start:start + columns]):
            with col:
                _render_html(
                    _insight_card_html(
                        str(card.get("title", "")),
                        str(card.get("value", "")),
                        str(card.get("copy")) if card.get("copy") is not None else None,
                        card.get("badges") if isinstance(card.get("badges"), list) else None,
                    )
                )


def display_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "epoch": "训练轮次",
        "train_loss": "训练损失",
        "val_loss": "验证损失",
        "auc": "AUC",
        "ap": "AP",
        "eer": "EER",
        "accuracy": "准确率",
        "macro_f1": "Macro-F1",
        "variant": "实验变体",
    }
    return df.rename(columns={k: v for k, v in rename.items() if k in df.columns})


def display_variant_name(name: str) -> str:
    return {
        "audio_only": "单音频消融",
        "visual_only": "单视觉消融",
    }.get(str(name), str(name))


def build_public_benchmark_table(main: dict[str, pd.DataFrame], avff: dict) -> pd.DataFrame:
    fake_row = _latest_nonempty(main["FakeAVCeleb"], ["auc", "ap", "eer"])
    ffpp_row = _best_row(main["FF++"], "auc")
    lavdf_row = _best_row(main["LAV-DF"], "auc")

    rows = []
    if fake_row is not None:
        rows.append(
            {
                "方案": "EmoSync",
                "场景": "FakeAVCeleb",
                "核心表现": f"AUC {_fmt(fake_row.get('auc'))}",
                "补充表现": f"AP {_fmt(fake_row.get('ap'))} / EER {_fmt(fake_row.get('eer'))}",
                "说明": "主系统，关注语音情绪与表情的一致性",
            }
        )
    if avff:
        best_auc = avff.get("best_auc")
        best_epoch = None
        best_ap = None
        best_acc = None
        for epoch, metrics in avff.get("history", {}).items():
            if _fmt(metrics.get("auc")) == _fmt(best_auc):
                best_epoch = epoch
                best_ap = metrics.get("ap")
                best_acc = metrics.get("acc")
                break
        rows.append(
            {
                "方案": "AVFF Path-B",
                "场景": "FakeAVCeleb",
                "核心表现": f"AUC {_fmt(best_auc)}",
                "补充表现": f"AP {_fmt(best_ap)} / ACC {_pct(best_acc)}",
                "说明": f"接入的参考方法，最佳轮次 {best_epoch or '暂无'}",
            }
        )
    if ffpp_row is not None:
        rows.append(
            {
                "方案": "EmoSync 单视觉",
                "场景": "FF++",
                "核心表现": f"AUC {_fmt(ffpp_row.get('auc'))}",
                "补充表现": f"AP {_fmt(ffpp_row.get('ap'))} / EER {_fmt(ffpp_row.get('eer'))}",
                "说明": "跨操作参考结果，当前版本采用随机切分评估",
            }
        )
    if lavdf_row is not None:
        rows.append(
            {
                "方案": "EmoSync LAV-DF",
                "场景": "LAV-DF",
                "核心表现": f"AUC {_fmt(lavdf_row.get('auc'))}",
                "补充表现": f"AP {_fmt(lavdf_row.get('ap'))} / EER {_fmt(lavdf_row.get('eer'))}",
                "说明": "更贴近真实视频合成场景的补充验证",
            }
        )
    return pd.DataFrame(rows)


def build_ablation_table(main: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ablation = main["Ablation"]
    if ablation.empty:
        return pd.DataFrame()
    rows = []
    for _, row in ablation.iterrows():
        rows.append(
            {
                "版本": display_variant_name(str(row.get("variant", "ablation"))),
                "AUC": _fmt(row.get("auc")),
                "AP": _fmt(row.get("ap")),
                "EER": _fmt(row.get("eer")),
                "变化": "缺少对应模态后的性能变化",
            }
        )
    return pd.DataFrame(rows)


def show_header():
    st.markdown(
        """
        <div class="header-container">
            <h1 class="header-title">
                <span>🛡️ EmoSync 智能鉴伪台</span>
            </h1>
            <div class="header-subtitle">面向音视频情绪协同的深度伪造防范与智能识别系统</div>
            <div class="header-pills">
                <span class="header-pill">✨ 音视频多模态</span>
                <span class="header-pill">🧠 情感一致性判别</span>
                <span class="header-pill">📊 公开数据可信验证</span>
                <span class="header-pill">⚡ 实时协同推断</span>
            </div>
        </div>
        <div class="section-band">
            <strong>系统简介</strong><br>
            识别一段视频是否真实自然，不能单独分析人脸或声音。<strong>EmoSync</strong> 同时提取和分析语音中的情绪起伏波动、
            画面中的表情微动作，并基于音视频情绪之间的跨模态时序协同度，穿透深度伪造痕迹。本平台可精准发现“表情不自然”、“音画情绪割裂”等高级深度伪造手段，为可信内容安全提供坚实保障。
        </div>
        """,
        unsafe_allow_html=True,
    )


def detect_tab(main: dict[str, pd.DataFrame], avff: dict):
    fake_row = _latest_nonempty(main["FakeAVCeleb"], ["auc", "ap", "eer"])
    cremad_row = _best_row(main["CREMA-D"], "macro_f1")
    benchmark_table = build_public_benchmark_table(main, avff)
    visual_only_auc = None
    if not main["Ablation"].empty:
        visual_only = main["Ablation"].loc[main["Ablation"]["variant"] == "visual_only"]
        if not visual_only.empty:
            visual_only_auc = pd.to_numeric(visual_only.iloc[0].get("auc"), errors="coerce")

    gain = None
    if fake_row is not None and visual_only_auc is not None and not pd.isna(visual_only_auc):
        gain = float(pd.to_numeric(fake_row.get("auc"), errors="coerce")) - float(visual_only_auc)

    avff_best_auc = pd.to_numeric(avff.get("best_auc"), errors="coerce") if avff else None
    avff_final_acc = pd.to_numeric(avff.get("final", {}).get("acc"), errors="coerce") if avff else None

    st.subheader("检测台")
    upload = st.file_uploader("上传待检测视频", type=["mp4", "avi", "mov", "mkv"], key="emosync_upload_file")
    upload_token = f"{upload.name}:{upload.size}" if upload is not None else None
    if st.session_state.get("emosync_upload_token") != upload_token:
        st.session_state["emosync_upload_token"] = upload_token
        st.session_state["emosync_detection_result"] = None
        st.session_state["emosync_detection_error"] = None

    left, right = st.columns([1.15, 0.85])
    with left:
        if upload is not None:
            st.video(upload)
        else:
            st.markdown(
                """
                <div class="upload-placeholder">
                    <div class="upload-icon">🎥</div>
                    <div class="upload-title">等待上传视频文件</div>
                    <div class="upload-text">请在上方区域上传待鉴伪视频，系统将自动进行音画分离及情绪协同度检测。</div>
                    <div class="upload-tip">建议：正脸清晰、发音连贯、时长在3-12秒以内的视频最佳</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        checkpoint_ready = MAIN_CKPT.exists()
        result = st.session_state.get("emosync_detection_result")
        error = st.session_state.get("emosync_detection_error")
        
        # Color coding current state indicator
        state_color = "var(--text-muted)"
        state_bg = "var(--background)"
        state_border = "var(--border-color)"
        if not checkpoint_ready:
            state_text = "❌ 模型文件缺失"
            state_color = "var(--danger)"
            state_bg = "var(--danger-light)"
            state_border = "#fca5a5"
        elif upload is None:
            state_text = "📥 等待上传视频"
        elif result:
            state_text = "✅ 检测分析完成"
            state_color = "var(--success)"
            state_bg = "var(--success-light)"
            state_border = "#a7f3d0"
        else:
            state_text = "⚡ 就绪，可开始检测"
            state_color = "var(--primary)"
            state_bg = "var(--primary-light)"
            state_border = "#c7d2fe"

        st.markdown(
            f"""
            <div class="section-band" style="border-left: 4px solid {state_color}; background-color: {state_bg}; border-color: {state_border}; margin-top: 0.5rem;">
                <div style="font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0; color: var(--text-muted); font-weight: bold; margin-bottom: 0.35rem;">当前状态</div>
                <strong style="color: {state_color}; font-size: 1.05rem;">{state_text}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        start_detection = st.button(
            "开始检测",
            type="primary",
            use_container_width=True,
            disabled=(upload is None or not checkpoint_ready),
        )
        if start_detection:
            st.session_state["emosync_detection_error"] = None
            try:
                with st.spinner("正在提取多模态情绪协同度并分析..."):
                    detection_result = run_detection(upload)
                    st.session_state["emosync_detection_result"] = detection_result
                    _record_detection(upload, detection_result)
            except Exception as exc:
                st.session_state["emosync_detection_result"] = None
                st.session_state["emosync_detection_error"] = str(exc)

        result = st.session_state.get("emosync_detection_result")
        error = st.session_state.get("emosync_detection_error")

        if not checkpoint_ready:
            st.error("主模型权重暂未就绪，当前无法执行上传检测。")
        elif error:
            st.error(error)
        elif result:
            c1, c2 = st.columns(2)
            with c1:
                metric_card("风险提示", str(result["risk"]))
                metric_card("音画一致性", str(result["consistency"]))
            with c2:
                metric_card("疑似概率", str(result["probability"]))
                metric_card("建议动作", str(result["action"]))
                
            risk_color = "var(--primary)"
            risk_bg = "var(--card-bg)"
            risk_border = "var(--border-color)"
            risk_val = str(result["risk"]).strip()
            if risk_val in {"高", "高风险"}:
                risk_color = "var(--danger)"
                risk_bg = "#fdf2f2"
                risk_border = "#fecaca"
            elif risk_val in {"中高", "中"}:
                risk_color = "var(--warning)"
                risk_bg = "#fffbeb"
                risk_border = "#fde68a"
            elif risk_val in {"较低", "稳定", "自然"}:
                risk_color = "var(--success)"
                risk_bg = "#ecfdf5"
                risk_border = "#a7f3d0"
                
            st.markdown(
                f"""
                <div class="section-band" style="border-left: 4px solid {risk_color}; background-color: {risk_bg}; border-color: {risk_border};">
                    <strong style="color: {risk_color}; font-size: 1.1rem;">🎯 {result["confidence"]}</strong><br>
                    <div style="margin-top: 0.5rem; line-height: 1.5; color: var(--text-main); font-weight: 500;">{result["issue"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("查看检测详情"):
                detail_df = pd.DataFrame(
                    [
                        ["可疑概率", result["probability"]],
                        ["音画协同分", f"{float(result['consistency_score']):.4f}"],
                        ["音频解析方式", str(result["audio_backend"])],
                    ],
                    columns=["项目", "结果"],
                )
                st.dataframe(detail_df, use_container_width=True, hide_index=True)
        elif upload is None:
            st.caption("先上传一段视频，系统才会开始分析。")
        else:
            st.caption("视频已就绪，点击上方按钮开始检测。")

    result = st.session_state.get("emosync_detection_result")
    if result:
        st.subheader("结果解释")
        st.markdown(
            f"""
            <div class="section-band" style="border-left: 4px solid var(--primary); background: linear-gradient(to right, #f8fafc, #ffffff); padding: 1.5rem;">
                <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0; color: var(--text-muted); font-weight: bold; margin-bottom: 0.5rem;">🔍 综合判读摘要</div>
                <div style="font-size: 1.05rem; line-height: 1.6; color: var(--text-main); font-weight: 500;">{result["summary"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        # Audio clue styles
        audio_color = "var(--success)"
        audio_bg = "#ecfdf5"
        if result["audio_label"] in {"明显异常"}:
            audio_color = "var(--danger)"
            audio_bg = "#fdf2f2"
        elif result["audio_label"] in {"存在异常", "轻微波动"}:
            audio_color = "var(--warning)"
            audio_bg = "#fffbeb"
            
        # Visual clue styles
        visual_color = "var(--success)"
        visual_bg = "#ecfdf5"
        if result["visual_label"] in {"明显异常"}:
            visual_color = "var(--danger)"
            visual_bg = "#fdf2f2"
        elif result["visual_label"] in {"存在异常", "轻微波动"}:
            visual_color = "var(--warning)"
            visual_bg = "#fffbeb"
            
        # Sync clue styles
        sync_color = "var(--success)"
        sync_bg = "#ecfdf5"
        if result["consistency"] in {"明显偏弱"}:
            sync_color = "var(--danger)"
            sync_bg = "#fdf2f2"
        elif result["consistency"] in {"偏弱", "轻微波动"}:
            sync_color = "var(--warning)"
            sync_bg = "#fffbeb"

        explain_cols = st.columns(3)
        with explain_cols[0]:
            st.markdown(
                f"""
                <div class="section-band" style="border-left: 4px solid {audio_color}; background-color: {audio_bg}; height: 100%;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <strong style="color: var(--text-main); font-size: 1rem;">🔊 声音线索</strong>
                        <span class="badge" style="background: white; border-color: {audio_color}; color: {audio_color};">{result["audio_label"]}</span>
                    </div>
                    <div style="font-size: 0.9rem; line-height: 1.5; color: var(--text-main);">{result["audio_text"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with explain_cols[1]:
            st.markdown(
                f"""
                <div class="section-band" style="border-left: 4px solid {visual_color}; background-color: {visual_bg}; height: 100%;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <strong style="color: var(--text-main); font-size: 1rem;">👁️ 画面线索</strong>
                        <span class="badge" style="background: white; border-color: {visual_color}; color: {visual_color};">{result["visual_label"]}</span>
                    </div>
                    <div style="font-size: 0.9rem; line-height: 1.5; color: var(--text-main);">{result["visual_text"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with explain_cols[2]:
            st.markdown(
                f"""
                <div class="section-band" style="border-left: 4px solid {sync_color}; background-color: {sync_bg}; height: 100%;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <strong style="color: var(--text-main); font-size: 1rem;">🔗 协同线索</strong>
                        <span class="badge" style="background: white; border-color: {sync_color}; color: {sync_color};">{result["consistency"]}</span>
                    </div>
                    <div style="font-size: 0.9rem; line-height: 1.5; color: var(--text-main);">{result["sync_text"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        score_df = pd.DataFrame(
            [
                ["声音线索", f"{float(result['audio_score']):.4f}", str(result["audio_label"])],
                ["画面线索", f"{float(result['visual_score']):.4f}", str(result["visual_label"])],
                ["协同线索", f"{float(result['consistency_score']):.4f}", str(result["consistency"])],
            ],
            columns=["线索", "分值", "状态"],
        )
        st.dataframe(score_df, use_container_width=True, hide_index=True)

        st.subheader("证据摘要")
        st.markdown(
            """
            <div class="section-band">
            系统会从当前视频中抽取一组关键帧，并同步查看声音频谱与波形起伏，用来判断声音、表情和两者配合是否自然。
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**关键帧**")
        keyframes = result.get("keyframes", [])
        keyframe_timestamps = result.get("keyframe_timestamps", [])
        for start in range(0, len(keyframes), 4):
            cols = st.columns(4)
            for offset, col in enumerate(cols):
                idx = start + offset
                if idx >= len(keyframes):
                    continue
                caption = f"{float(keyframe_timestamps[idx]):.2f}s"
                with col:
                    st.image(keyframes[idx], caption=caption, use_container_width=True)

        audio_cols = st.columns([1.05, 0.95])
        with audio_cols[0]:
            st.markdown("**声音频谱**")
            st.image(result["mel_image"], caption="频谱摘要", use_container_width=True)
        with audio_cols[1]:
            st.markdown("**声音起伏**")
            waveform_df = pd.DataFrame(
                {
                    "时间(s)": result.get("waveform_times", []),
                    "振幅": result.get("waveform_preview", []),
                }
            )
            if waveform_df.empty:
                st.info("这段视频当前没有读取到声音摘要。")
            else:
                st.line_chart(waveform_df.set_index("时间(s)")["振幅"])

        timeline = result.get("timeline", [])
        if timeline:
            st.subheader("时间轴摘要")
            st.markdown(
                f"""
                <div class="section-band">
                以下时间轴对应本次实际分析的前 <strong>{float(result.get("analyzed_duration", 0.0)):.1f}</strong> 秒，
                用来提示哪些片段更值得优先回看。
                </div>
                """,
                unsafe_allow_html=True,
            )
            timeline_df = pd.DataFrame(timeline)
            chart_df = timeline_df[["中心点", "关注度"]].set_index("中心点")
            st.line_chart(chart_df["关注度"])

            st.markdown("**优先回看片段**")
            focus_records = timeline_df.sort_values("关注度", ascending=False).head(3).to_dict("records")
            for item in focus_records:
                _render_html(_focus_item_html(item))
            with st.expander("查看完整时间轴"):
                st.dataframe(
                    timeline_df[["时间段", "状态", "关注度", "片段概率", "片段协同", "说明"]],
                    use_container_width=True,
                    hide_index=True,
                )

        st.subheader("导出结果")
        st.markdown(
            """
            <div class="section-band">
            可下载本次结论、关键帧、音频证据和时间轴，便于保存与复查。
            </div>
            """,
            unsafe_allow_html=True,
        )
        export_stem = _safe_export_stem(str(result.get("source_name", "emosync_detection")))
        export_bundle = _build_export_bundle(str(result.get("source_name", export_stem)), result)
        export_json = json.dumps(_serializable_result(result), ensure_ascii=False, indent=2).encode("utf-8")
        export_cols = st.columns(2)
        with export_cols[0]:
            st.download_button(
                "下载检测包",
                data=export_bundle,
                file_name=f"{export_stem}_emosync_report.zip",
                mime="application/zip",
                use_container_width=True,
            )
        with export_cols[1]:
            st.download_button(
                "下载结构化结果",
                data=export_json,
                file_name=f"{export_stem}_result.json",
                mime="application/json",
                use_container_width=True,
            )

    history = st.session_state.get("emosync_detection_history", [])
    if history:
        st.subheader("最近检测")
        _render_history_cards(history)

    st.subheader("识别概览")
    summary_cols = st.columns(4)
    with summary_cols[0]:
        metric_card("主场景 AUC", _fmt(fake_row.get("auc") if fake_row is not None else None))
    with summary_cols[1]:
        metric_card("主场景 AP", _fmt(fake_row.get("ap") if fake_row is not None else None))
    with summary_cols[2]:
        metric_card("主场景 EER", _fmt(fake_row.get("eer") if fake_row is not None else None))
    with summary_cols[3]:
        metric_card("多模态增益", _fmt(gain) if gain is not None else "暂无")

    st.markdown(
        f"""
        <div class="section-band">
        在 FakeAVCeleb 主场景中，系统当前记录的 AUC 为
        <strong>{_fmt(fake_row.get("auc") if fake_row is not None else None)}</strong>，
        相比只看画面的版本，多模态方案额外获得
        <strong>{_fmt(gain) if gain is not None else "暂无"}</strong>
        的 AUC 提升。
        </div>
        """,
        unsafe_allow_html=True,
    )

    overview_cols = st.columns([1.05, 0.95])
    with overview_cols[0]:
        _render_insight_cards(
            [
                {
                    "title": "主识别场景",
                    "value": "FakeAVCeleb",
                    "copy": "音频与画面都可能存在伪造风险，适合直接观察多模态判别能力。",
                },
                {
                    "title": "情绪先验能力",
                    "value": _fmt(cremad_row.get("macro_f1") if cremad_row is not None else None),
                    "copy": "来自 CREMA-D 的 Macro-F1，反映系统对真实情绪表达对应关系的掌握程度。",
                },
                {
                    "title": "对比方法最佳 AUC",
                    "value": _fmt(avff_best_auc),
                    "copy": "当前已接入的 AVFF 参考结果。",
                },
            ],
            columns=1,
        )
    with overview_cols[1]:
        if benchmark_table.empty:
            st.warning("公开结果摘要暂未载入。")
        else:
            benchmark_cards = []
            for row in benchmark_table.to_dict("records"):
                benchmark_cards.append(
                    {
                        "title": f"{row['方案']} · {row['场景']}",
                        "value": str(row["核心表现"]),
                        "copy": f"{row['补充表现']} | {row['说明']}",
                    }
                )
            _render_insight_cards(benchmark_cards, columns=1)

        quick_cols = st.columns(2)
        with quick_cols[0]:
            metric_card("CREMA-D Macro-F1", _fmt(cremad_row.get("macro_f1") if cremad_row is not None else None))
        with quick_cols[1]:
            metric_card("AVFF 最终准确率", _fmt(avff_final_acc) if avff else "暂无")

    st.subheader("系统会看什么")
    cols = st.columns(3)
    with cols[0]:
        st.markdown(
            """
            <div class="section-band">
            <strong>声音线索</strong><br>
            情绪强弱、语调起伏和说话节奏是否自然。
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            """
            <div class="section-band">
            <strong>表情线索</strong><br>
            面部动作、情绪表情和说话时的视觉变化是否连贯。
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            """
            <div class="section-band">
            <strong>协同线索</strong><br>
            声音和表情是否像同一个人在同一时刻自然表达。
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("结果组成")
    _render_insight_cards(
        [
            {
                "title": "真假概率",
                "value": "是否需要继续核查",
                "copy": "先看整体可疑程度，再决定是否进一步复核。",
            },
            {
                "title": "风险等级",
                "value": "高风险优先处理",
                "copy": "高、中高、中、较低四档会同步显示。",
            },
            {
                "title": "一致性线索",
                "value": "定位问题出现的位置",
                "copy": "帮助区分异常更偏向声音、画面还是音画配合。",
            },
            {
                "title": "可视化摘要",
                "value": "关键帧 + 频谱 + 时间轴",
                "copy": "把抽象分数落到更直观的证据上。",
            },
        ],
        columns=2,
    )

    chart_cols = st.columns(2)
    with chart_cols[0]:
        _image(OUTPUTS / "fakeavceleb" / "roc.png", "FakeAVCeleb ROC 曲线")
    with chart_cols[1]:
        _image(OUTPUTS / "fakeavceleb" / "confusion.png", "FakeAVCeleb 混淆矩阵")

    st.subheader("系统当前能力")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("主场景 AUC", _fmt(fake_row.get("auc") if fake_row is not None else None))
    with c2:
        metric_card("主场景 AP", _fmt(fake_row.get("ap") if fake_row is not None else None))
    with c3:
        metric_card("情绪先验 Macro-F1", _fmt(cremad_row.get("macro_f1") if cremad_row is not None else None))
    with c4:
        metric_card("多模态增益", _fmt(gain) if gain is not None else "暂无")


def results_tab(main: dict[str, pd.DataFrame]):
    dataset = st.segmented_control(
        "数据集",
        options=["FakeAVCeleb", "CREMA-D", "FF++", "LAV-DF"],
        default="FakeAVCeleb",
    )
    folder_map = {
        "FakeAVCeleb": OUTPUTS / "fakeavceleb",
        "CREMA-D": OUTPUTS / "cremad",
        "FF++": OUTPUTS / "ffplusplus",
        "LAV-DF": OUTPUTS / "lavdf",
    }
    df = main[dataset]
    folder = folder_map[dataset]

    st.subheader(f"{dataset} 识别表现")
    if df.empty:
        st.warning("当前还没有读取到这组场景的结果。")
        return

    dataset_copy = {
        "FakeAVCeleb": "主检测场景，音频和画面都可能存在伪造。",
        "CREMA-D": "情绪先验场景，用来学习真实表达中的音画对应关系。",
        "FF++": "视觉参考场景，用来观察单视觉条件下的识别表现。",
        "LAV-DF": "更偏向真实视频合成风险的补充场景。",
    }
    dataset_focus = {
        "FakeAVCeleb": "更能直接体现多模态方案在真实风险场景下的价值。",
        "CREMA-D": "更关注真实情绪和表情的自然协同，而不是伪造痕迹本身。",
        "FF++": "更偏向画面侧参考，可作为主场景之外的补充观察。",
        "LAV-DF": "更适合检验模型在长视频、真实环境和复杂来源下的稳定性。",
    }
    epoch_copy = {
        "FakeAVCeleb": "该轮次对应当前记录中的最佳 AUC。",
        "CREMA-D": "该轮次对应当前记录中的最佳 Macro-F1。",
        "FF++": "该轮次对应当前记录中的最佳 AUC。",
        "LAV-DF": "该轮次对应当前记录中的最佳 AUC。",
    }

    metric_for_best = "macro_f1" if dataset == "CREMA-D" else "auc"
    best = _best_row(df, metric_for_best)
    best_epoch = _fmt(best.get("epoch"), 0) if best is not None and "epoch" in best else "暂无"
    support_label = "准确率" if dataset == "CREMA-D" else "AP"
    support_key = "accuracy" if dataset == "CREMA-D" else "ap"
    third_label = "Macro-F1" if dataset == "CREMA-D" else "EER"
    third_key = "macro_f1" if dataset == "CREMA-D" else "eer"

    _render_insight_cards(
        [
            {
                "title": "场景定位",
                "value": dataset_copy[dataset],
                "copy": dataset_focus[dataset],
            },
            {
                "title": "最佳轮次",
                "value": best_epoch,
                "copy": epoch_copy[dataset],
            },
            {
                "title": "核心结论",
                "value": f"{'Macro-F1' if dataset == 'CREMA-D' else 'AUC'} {_fmt(best.get(metric_for_best) if best is not None else None)}",
                "copy": f"{support_label} {_fmt(best.get(support_key) if best is not None else None)} / {third_label} {_fmt(best.get(third_key) if best is not None else None)}",
            },
        ],
        columns=3,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("核心指标", _fmt(best.get(metric_for_best) if best is not None else None))
    with c2:
        metric_card("最佳轮次", best_epoch)
    with c3:
        label = "Macro-F1" if dataset == "CREMA-D" else "AP"
        key = "macro_f1" if dataset == "CREMA-D" else "ap"
        metric_card(label, _fmt(best.get(key) if best is not None else None))
    with c4:
        label = "准确率" if dataset == "CREMA-D" else "EER"
        key = "accuracy" if dataset == "CREMA-D" else "eer"
        metric_card(label, _fmt(best.get(key) if best is not None else None))

    st.subheader("训练走势")
    show_loss_curve = dataset != "FakeAVCeleb"
    trend_cols = st.columns(2 if show_loss_curve else 1)
    if show_loss_curve:
        with trend_cols[0]:
            if {"train_loss", "val_loss"}.intersection(df.columns):
                loss_cols = [col for col in ["train_loss", "val_loss"] if col in df.columns]
                st.markdown('<div class="chart-band"><strong>损失变化</strong></div>', unsafe_allow_html=True)
                loss_chart = df[[col for col in ["epoch", *loss_cols] if col in df.columns]].copy()
                if "epoch" in loss_chart.columns:
                    loss_chart = loss_chart.set_index("epoch")
                st.line_chart(loss_chart.rename(columns={"train_loss": "训练损失", "val_loss": "验证损失"}))
            else:
                st.info("当前没有读取到损失走势。")
    with trend_cols[-1]:
        metric_candidates = ["macro_f1", "accuracy"] if dataset == "CREMA-D" else ["auc", "ap", "eer"]
        available_metrics = [col for col in metric_candidates if col in df.columns]
        if available_metrics:
            st.markdown('<div class="chart-band"><strong>指标变化</strong></div>', unsafe_allow_html=True)
            metric_chart = df[[col for col in ["epoch", *available_metrics] if col in df.columns]].copy()
            if "epoch" in metric_chart.columns:
                metric_chart = metric_chart.set_index("epoch")
            rename_map = {"macro_f1": "Macro-F1", "accuracy": "准确率", "auc": "AUC", "ap": "AP", "eer": "EER"}
            st.line_chart(metric_chart.rename(columns=rename_map))
        else:
            st.info("当前没有读取到指标走势。")

    with st.expander("查看详细评分"):
        st.dataframe(display_metrics_df(df), use_container_width=True, hide_index=True)

    st.subheader("评估图表")
    if dataset == "FakeAVCeleb":
        image_cols = st.columns(3)
        with image_cols[0]:
            _image(folder / "confusion.png", f"{dataset} 混淆矩阵")
        with image_cols[1]:
            _image(folder / "roc.png", f"{dataset} ROC 曲线")
        with image_cols[2]:
            _image(folder / "pr.png", f"{dataset} PR 曲线")
    else:
        image_cols = st.columns(2)
        with image_cols[0]:
            _image(folder / "loss.png", f"{dataset} 损失曲线")
        with image_cols[1]:
            _image(folder / "confusion.png", f"{dataset} 混淆矩阵")

        if dataset != "CREMA-D":
            image_cols = st.columns(2)
            with image_cols[0]:
                _image(folder / "roc.png", f"{dataset} ROC 曲线")
            with image_cols[1]:
                _image(folder / "pr.png", f"{dataset} PR 曲线")


def comparison_tab(main: dict[str, pd.DataFrame], avff: dict):
    st.subheader("可信依据")
    table = build_public_benchmark_table(main, avff)
    if table.empty:
        st.warning("当前还没有读取到对照结果。")
    else:
        cards = []
        for row in table.to_dict("records"):
            cards.append(
                {
                    "title": f"{row['方案']} · {row['场景']}",
                    "value": str(row["核心表现"]),
                    "copy": f"{row['补充表现']} | {row['说明']}",
                }
            )
        _render_insight_cards(cards, columns=3)

    fake_row = _latest_nonempty(main["FakeAVCeleb"], ["auc", "ap", "eer"])
    main_auc = pd.to_numeric(fake_row.get("auc"), errors="coerce") if fake_row is not None else None
    avff_best_auc = pd.to_numeric(avff.get("best_auc"), errors="coerce") if avff else None
    visual_only_auc = None
    if not main["Ablation"].empty:
        visual_only = main["Ablation"].loc[main["Ablation"]["variant"] == "visual_only"]
        if not visual_only.empty:
            visual_only_auc = pd.to_numeric(visual_only.iloc[0].get("auc"), errors="coerce")

    delta_vs_avff = (
        float(main_auc) - float(avff_best_auc)
        if main_auc is not None and avff_best_auc is not None and not pd.isna(main_auc) and not pd.isna(avff_best_auc)
        else None
    )
    delta_vs_visual = (
        float(main_auc) - float(visual_only_auc)
        if main_auc is not None and visual_only_auc is not None and not pd.isna(main_auc) and not pd.isna(visual_only_auc)
        else None
    )

    summary_cols = st.columns(3)
    with summary_cols[0]:
        metric_card("主场景 AUC", _fmt(main_auc))
    with summary_cols[1]:
        metric_card("相对 AVFF AUC 差值", _fmt(delta_vs_avff) if delta_vs_avff is not None else "暂无")
    with summary_cols[2]:
        metric_card("相对单视觉增益", _fmt(delta_vs_visual) if delta_vs_visual is not None else "暂无")

    st.markdown(
        """
        <div class="section-band">
        先看同类场景下的整体结果，再看拆掉单个模态后的变化，更容易判断性能来自哪里。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("多模态贡献")
    ablation_table = build_ablation_table(main)
    if ablation_table.empty:
        st.warning("多模态贡献图表稍后补入。")
    else:
        ablation = main["Ablation"]
        ablation_cards = []
        for _, row in ablation.iterrows():
            variant = display_variant_name(str(row.get("variant", "ablation")))
            auc_value = pd.to_numeric(row.get("auc"), errors="coerce")
            delta_text = "差值暂无"
            if main_auc is not None and not pd.isna(main_auc) and not pd.isna(auc_value):
                delta_text = f"相对主方案 AUC 低 {_fmt(float(main_auc) - float(auc_value))}"
            ablation_cards.append(
                {
                    "title": variant,
                    "value": f"AUC {_fmt(auc_value)}",
                    "copy": f"AP {_fmt(row.get('ap'))} / EER {_fmt(row.get('eer'))} | {delta_text}",
                }
            )
        _render_insight_cards(ablation_cards, columns=2)

        chart_df = ablation.copy()
        chart_df["variant"] = chart_df["variant"].map(display_variant_name)
        chart_df = chart_df.rename(columns={"auc": "AUC", "ap": "AP", "eer": "EER"})
        st.markdown('<div class="chart-band"><strong>消融对照</strong></div>', unsafe_allow_html=True)
        st.bar_chart(chart_df.set_index("variant")[["AUC", "AP", "EER"]])
        _image(OUTPUTS / "ablation" / "fakeavceleb" / "ablation.png", "FakeAVCeleb 消融实验图")

    st.subheader("对比方法训练走势")
    if avff:
        history = pd.DataFrame.from_dict(avff.get("history", {}), orient="index")
        if not history.empty:
            history.index = history.index.astype(int)
            history = history.sort_index()
            chart_history = history.rename(columns={"auc": "AUC", "ap": "AP", "acc": "准确率"})
            st.markdown('<div class="chart-band"><strong>AVFF Path-B</strong></div>', unsafe_allow_html=True)
            st.line_chart(chart_history[["AUC", "AP", "准确率"]])
            _image(AVFF_OUTPUTS / "logs" / "training.png", "AVFF Path-B 训练曲线")
    else:
        st.warning("对比方法图表稍后补入。")


def compare_results_tab():
    st.subheader("多视频对比")
    records = st.session_state.get("emosync_compare_records", [])
    if not records:
        st.info("先完成几次检测，再回来挑选需要并排查看的视频。")
        return

    st.markdown(
        """
        <div class="section-band">
        已收录最近的检测结果。筛选后选择 2 至 3 条，即可并排查看风险差异、线索状态和回看重点。
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_risks = ["全部", "高", "中高", "中", "较低"]
    filter_cols = st.columns([1.2, 1.4, 1.4])
    with filter_cols[0]:
        selected_risk = st.segmented_control("风险筛选", options=available_risks, default="全部")
    with filter_cols[1]:
        sort_mode = st.segmented_control(
            "排序方式",
            options=["最新优先", "概率优先", "风险优先"],
            default="最新优先",
        )
    with filter_cols[2]:
        st.markdown(
            f"""
            <div class="section-band">
            当前可对比结果 <strong>{len(records)}</strong> 条
            </div>
            """,
            unsafe_allow_html=True,
        )

    filtered_records = [
        record for record in records
        if selected_risk == "全部" or record.get("风险提示") == selected_risk
    ]

    if not filtered_records:
        st.warning("当前筛选条件下还没有可对比的结果。")
        return

    risk_rank = {"高": 4, "中高": 3, "中": 2, "较低": 1}
    if sort_mode == "概率优先":
        filtered_records = sorted(filtered_records, key=lambda item: float(item.get("疑似概率值", 0.0)), reverse=True)
    elif sort_mode == "风险优先":
        filtered_records = sorted(
            filtered_records,
            key=lambda item: (
                risk_rank.get(str(item.get("风险提示", "")), 0),
                float(item.get("疑似概率值", 0.0)),
            ),
            reverse=True,
        )

    option_map = {
        f"{record['标签']} · {record['文件']} · {record['疑似概率']}": record
        for record in filtered_records
    }
    default_selection = list(option_map.keys())[: min(3, len(option_map))]
    selected_keys = st.multiselect(
        "选择对比对象",
        options=list(option_map.keys()),
        default=default_selection,
        max_selections=3,
        placeholder="选择 2 到 3 个结果进行对比",
    )

    manage_cols = st.columns([1.6, 1, 1])
    with manage_cols[0]:
        manage_keys = st.multiselect(
            "管理对象",
            options=list(option_map.keys()),
            default=[],
            placeholder="选择想删除的结果",
            key="emosync_manage_selection",
        )
    with manage_cols[1]:
        delete_selected = st.button("删除所选", use_container_width=True, disabled=not manage_keys)
    with manage_cols[2]:
        clear_all = st.button("清空全部结果", use_container_width=True, disabled=not records)

    if delete_selected and manage_keys:
        _delete_compare_records([option_map[key]["record_id"] for key in manage_keys])
        st.rerun()

    if clear_all:
        _clear_compare_records()
        st.rerun()

    _render_compare_overview_cards(filtered_records)

    if len(selected_keys) < 2:
        st.caption("至少选择两个结果，才能开始并排对比。")
        return

    selected_records = [option_map[key] for key in selected_keys]

    compare_df = pd.DataFrame(
        [
            {
                "结果": record["标签"],
                "疑似概率": record["疑似概率值"],
                "声音分": record["声音分"],
                "画面分": record["画面分"],
                "协同分": record["协同分"],
            }
            for record in selected_records
        ]
    ).set_index("结果")

    st.markdown("**分数对照**")
    st.bar_chart(compare_df)

    cols = st.columns(len(selected_records))
    for col, record in zip(cols, selected_records):
        with col:
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-card-title">{html.escape(str(record["标签"]))}</div>
                    <div class="result-card-file">{html.escape(str(record["文件"]))}</div>
                    <div class="result-card-grid">
                        <div class="label">风险提示</div><div>{_badge_html(str(record["风险提示"]))}</div>
                        <div class="label">疑似概率</div><div>{html.escape(str(record["疑似概率"]))}</div>
                        <div class="label">音画一致性</div><div>{_badge_html(str(record["音画一致性"]))}</div>
                        <div class="label">建议动作</div><div>{html.escape(str(record["建议动作"]))}</div>
                    </div>
                    <div class="badge-row">
                        {_badge_html(str(record["音频线索"]), "声音")}
                        {_badge_html(str(record["画面线索"]), "画面")}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if record.get("封面帧") is not None:
                st.image(record["封面帧"], caption="抽取画面", use_container_width=True)
            st.markdown(
                f"""
                <div class="section-band">
                <strong>判读摘要</strong><br>
                {html.escape(str(record["判读摘要"]))}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="section-band">
                <strong>补充判断</strong><br>
                {html.escape(str(record["补充说明"]))}
                </div>
                """,
                unsafe_allow_html=True,
            )
            top_segments = record.get("时间轴重点", [])
            if top_segments:
                st.markdown("**回看重点**")
                for item in top_segments:
                    _render_html(_focus_item_html(item))


def assets_tab():
    st.subheader("资料中心")
    asset_catalog = {
        "FakeAVCeleb": {
            "copy": "主场景图表，集中查看当前模型在音画同时存在风险时的表现。",
            "items": [
                ("ROC 曲线", OUTPUTS / "fakeavceleb" / "roc.png"),
                ("PR 曲线", OUTPUTS / "fakeavceleb" / "pr.png"),
                ("混淆矩阵", OUTPUTS / "fakeavceleb" / "confusion.png"),
            ],
        },
        "CREMA-D": {
            "copy": "情绪先验图表，可查看预训练阶段的收敛情况。",
            "items": [
                ("混淆矩阵", OUTPUTS / "cremad" / "confusion.png"),
                ("损失曲线", OUTPUTS / "cremad" / "loss.png"),
            ],
        },
        "FF++": {
            "copy": "视觉参考图表，用来补看单视觉条件下的结果。",
            "items": [
                ("ROC 曲线", OUTPUTS / "ffplusplus" / "roc.png"),
                ("PR 曲线", OUTPUTS / "ffplusplus" / "pr.png"),
                ("混淆矩阵", OUTPUTS / "ffplusplus" / "confusion.png"),
                ("损失曲线", OUTPUTS / "ffplusplus" / "loss.png"),
            ],
        },
        "LAV-DF": {
            "copy": "补充场景图表，用来查看更贴近真实视频合成风险的数据表现。",
            "items": [
                ("ROC 曲线", OUTPUTS / "lavdf" / "roc.png"),
                ("PR 曲线", OUTPUTS / "lavdf" / "pr.png"),
                ("混淆矩阵", OUTPUTS / "lavdf" / "confusion.png"),
                ("损失曲线", OUTPUTS / "lavdf" / "loss.png"),
            ],
        },
        "对比与消融": {
            "copy": "集中查看多模态消融结果、LAV-DF 消融和 AVFF 对比方法训练曲线。",
            "items": [
                ("多模态消融图", OUTPUTS / "ablation" / "fakeavceleb" / "ablation.png"),
                ("LAV-DF 消融图", OUTPUTS / "ablation" / "lavdf" / "ablation.png"),
                ("AVFF Path-B 训练曲线", AVFF_OUTPUTS / "logs" / "training.png"),
            ],
        },
    }

    selected_group = st.segmented_control(
        "图表分类",
        options=list(asset_catalog.keys()),
        default="FakeAVCeleb",
    )
    selected_assets = asset_catalog[selected_group]

    _render_insight_cards(
        [
            {
                "title": "当前分类",
                "value": selected_group,
                "copy": selected_assets["copy"],
            },
            {
                "title": "图表数量",
                "value": f"{len(selected_assets['items'])} 张",
                "copy": "下方图表会随分类切换。",
            },
        ],
        columns=2,
    )

    items = selected_assets["items"]
    for start in range(0, len(items), 2):
        cols = st.columns(2)
        for col, item in zip(cols, items[start:start + 2]):
            title, path = item
            with col:
                _image(path, f"{selected_group} {title}")


def render_sidebar() -> str:
    page_copy = {
        "检测台": "上传视频后开始识别，查看结论、线索、证据和导出结果。",
        "多视频对比": "把最近检测过的视频并排放在一起，直接比较风险差异和回看重点。",
        "识别能力": "查看不同数据集上的训练走势、核心结果和评估图表。",
        "可信依据": "查看主系统、参考方法和消融结果之间的差异。",
        "资料中心": "按分类查看已经生成的图表文件。",
    }
    page_icons = {
        "检测台": "🔍 智能检测台",
        "多视频对比": "📊 多视频对比",
        "识别能力": "📈 识别能力",
        "可信依据": "🛡️ 可信依据",
        "资料中心": "📂 资料中心",
    }
    st.sidebar.markdown(
        """
        <div style="padding: 0.5rem 0; margin-bottom: 1rem; border-bottom: 1px solid #1e293b;">
            <div style="font-size: 1.25rem; font-weight: 800; color: white;">🛡️ EmoSync Dashboard</div>
            <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.25rem;">情绪协同智能鉴伪管理平台</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    active_page = st.sidebar.radio(
        "功能导航",
        options=list(page_copy.keys()),
        format_func=lambda x: page_icons.get(x, x),
        key="emosync_active_page",
    )
    
    st.sidebar.markdown(
        f"""
        <div style="font-size: 0.8rem; color: #94a3b8; background-color: #1e293b; padding: 0.75rem; border-radius: 8px; margin-top: 0.5rem; margin-bottom: 1rem; border-left: 3px solid #3b82f6;">
            {page_copy[active_page]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    checkpoint_ready = MAIN_CKPT.exists()
    result = st.session_state.get("emosync_detection_result")
    history = st.session_state.get("emosync_detection_history", [])
    compare_records = st.session_state.get("emosync_compare_records", [])
    latest = history[0] if history else None
    has_upload = st.session_state.get("emosync_upload_file") is not None

    if not checkpoint_ready:
        state_text = "模型文件缺失"
    elif result:
        state_text = "当前有检测结果"
    elif history:
        state_text = "已有历史记录"
    else:
        state_text = "等待开始"

    st.sidebar.markdown(
        f"""
        <div class="section-band">
        <strong>当前状态</strong><br>
        {html.escape(state_text)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    status_cols = st.sidebar.columns(2)
    with status_cols[0]:
        st.metric("历史记录", f"{len(history)} 条")
    with status_cols[1]:
        st.metric("对比结果", f"{len(compare_records)} 条")

    if result:
        st.sidebar.markdown("**当前结果**")
        current_cols = st.sidebar.columns(2)
        with current_cols[0]:
            st.metric("风险提示", str(result.get("risk", "暂无")))
        with current_cols[1]:
            st.metric("疑似概率", str(result.get("probability", "暂无")))
        st.sidebar.markdown(
            f"""
            <div class="section-band">
            <strong>音画一致性</strong><br>
            {html.escape(str(result.get("consistency", "暂无")))}<br><br>
            {html.escape(str(result.get("summary", "")))}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if latest:
        st.sidebar.markdown("**最近一条**")
        st.sidebar.markdown(
            f"""
            <div class="section-band">
            <strong>{html.escape(str(latest.get("文件", "")))}</strong><br>
            {_badge_html(str(latest.get("风险提示", "")), "风险")}
            {_badge_html(str(latest.get("音画一致性", "")), "音画")}
            <div class="small-muted" style="margin-top:0.55rem;">
            疑似概率 {html.escape(str(latest.get("疑似概率", "暂无")))}
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.sidebar.markdown("**快捷操作**")
    clear_current = st.sidebar.button(
        "清空当前检测",
        use_container_width=True,
        disabled=not result and not has_upload,
    )
    clear_history = st.sidebar.button(
        "清空历史与对比",
        use_container_width=True,
        disabled=not history and not compare_records,
    )

    if clear_current:
        _reset_detection_state(clear_upload=True)
        st.rerun()

    if clear_history:
        _clear_compare_records()
        st.rerun()

    return active_page


def main():
    main_results = load_main_results()
    avff_results = load_avff_results()
    show_header()

    active_page = render_sidebar()

    if active_page == "检测台":
        detect_tab(main_results, avff_results)
    elif active_page == "多视频对比":
        compare_results_tab()
    elif active_page == "识别能力":
        results_tab(main_results)
    elif active_page == "可信依据":
        comparison_tab(main_results, avff_results)
    else:
        assets_tab()


if __name__ == "__main__":
    main()
