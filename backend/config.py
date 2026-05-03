"""Application configuration shared across the backend."""

from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.onnx"

IMAGE_SIZE = 224
MIN_DATASET_BYTES = 500 * 1024 * 1024
MAX_DATASET_BYTES = 800 * 1024 * 1024
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ALLOWED_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]

LLM_MODEL_NAME = "distilgpt2"
ENABLE_LLM_ENV = "ENABLE_LLM_GENERATION"
