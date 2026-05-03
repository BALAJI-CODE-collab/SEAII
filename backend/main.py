import logging
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from .config import ALLOWED_ORIGINS, DATA_DIR, MAX_DATASET_BYTES, MIN_DATASET_BYTES, MAX_UPLOAD_BYTES
from .llm import explain_prediction
from .model import batch_predict, benchmark, get_model_status, predict
from .preprocessing import preprocess

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Steering Angle Prediction API",
    description="FastAPI backend for image-based steering angle inference.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


def get_dataset_status() -> dict[str, object]:
    data_path = Path(DATA_DIR)
    if not data_path.exists():
        return {"total_mb": 0, "is_ready": False, "message": "Dataset directory is missing."}

    total_bytes = sum(f.stat().st_size for f in data_path.rglob("*") if f.is_file())
    is_ready = MIN_DATASET_BYTES <= total_bytes <= MAX_DATASET_BYTES
    return {
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "is_ready": is_ready,
        "message": "Dataset is ready." if is_ready else "Dataset size must be between 500 MB and 800 MB.",
    }


@app.get("/")
def root() -> dict[str, str]:
    return {"status": "ok", "message": "Steering prediction backend is available."}


@app.get("/health")
def health() -> dict[str, object]:
    status = get_model_status()
    return {
        "status": "ok",
        "runtime": status.get("runtime", "unknown"),
        "onnx_provider": status.get("onnx_provider", "unknown"),
    }


@app.get("/model/status")
def model_status() -> dict[str, object]:
    return get_model_status()


@app.get("/dataset/status")
def dataset_status() -> dict[str, object]:
    return get_dataset_status()


@app.post("/predict")
async def predict_api(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Upload exceeds 10 MB limit.")

    try:
        image = preprocess(file_bytes)
        steering_angle = predict(image)
        explanation = explain_prediction(steering_angle)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    status = get_model_status()
    return {
        "steering_angle": steering_angle,
        "explanation": explanation,
        "runtime": status.get("runtime", "unknown"),
        "model_backend": "onnx",
    }


@app.post("/predict/batch")
async def predict_batch_api(files: list[UploadFile] = File(...)) -> dict[str, object]:
    if not files:
        raise HTTPException(status_code=400, detail="No images were uploaded for batch prediction.")

    file_bytes_list = []
    for file in files:
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="All uploaded files must be images.")
        content = await file.read()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail=f"Upload exceeds 10 MB limit for {file.filename}.")
        file_bytes_list.append(content)

    try:
        image_stack = np.stack([preprocess(b) for b in file_bytes_list], axis=0)
        predictions = batch_predict(image_stack)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}") from exc

    return {
        "predictions": predictions,
        "count": len(predictions),
        "runtime": get_model_status().get("runtime", "unknown"),
    }


@app.get("/benchmark")
def benchmark_api() -> dict[str, object]:
    status = get_model_status()
    if not status.get("onnx_model_exists", False):
        raise HTTPException(status_code=503, detail="ONNX model is unavailable for benchmark.")

    image = np.zeros((1, 3, 224, 224), dtype=np.float32)
    benchmark_result = benchmark(image)
    return {**status, **benchmark_result}
