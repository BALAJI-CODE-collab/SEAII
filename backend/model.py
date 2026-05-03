import logging
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import MODEL_PATH

logger = logging.getLogger(__name__)
DEBUG_INFERENCE = os.getenv("DEBUG_INFERENCE", "false").lower() == "true"


def _select_onnx_providers() -> list[str]:
    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    selected = [provider for provider in preferred if provider in available]
    return selected or ["CPUExecutionProvider"]


def _load_onnx_session() -> ort.InferenceSession:
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"ONNX model not found at {MODEL_PATH}")

    model_path = Path(MODEL_PATH)
    providers = _select_onnx_providers()
    logger.info(
        "Loading ONNX model from %s size_bytes=%s providers=%s",
        model_path,
        model_path.stat().st_size,
        providers,
    )
    session = ort.InferenceSession(str(model_path), providers=providers)
    logger.info(
        "Loaded ONNX model input=%s output=%s active_providers=%s",
        [(item.name, item.shape, item.type) for item in session.get_inputs()],
        [(item.name, item.shape, item.type) for item in session.get_outputs()],
        session.get_providers(),
    )
    return session


_ONNX_SESSION: ort.InferenceSession | None = None


def _predict_onnx(image: np.ndarray) -> float:
    global _ONNX_SESSION
    if _ONNX_SESSION is None:
        _ONNX_SESSION = _load_onnx_session()

    input_name = _ONNX_SESSION.get_inputs()[0].name
    output_name = _ONNX_SESSION.get_outputs()[0].name
    image = _prepare_input(image)
    result = _ONNX_SESSION.run([output_name], {input_name: image})
    output = np.asarray(result[0], dtype=np.float32)
    if DEBUG_INFERENCE:
        logger.info("ONNX raw output shape=%s values=%s", output.shape, output.flatten().tolist())
    return float(output.flatten()[0])


def _predict_onnx_batch(images: np.ndarray) -> list[float]:
    global _ONNX_SESSION
    if _ONNX_SESSION is None:
        _ONNX_SESSION = _load_onnx_session()

    input_name = _ONNX_SESSION.get_inputs()[0].name
    output_name = _ONNX_SESSION.get_outputs()[0].name
    images = _prepare_input(images)
    results = _ONNX_SESSION.run([output_name], {input_name: images})
    output = np.asarray(results[0], dtype=np.float32)
    if DEBUG_INFERENCE:
        logger.info("ONNX batch raw output shape=%s values=%s", output.shape, output.flatten().tolist())
    return [float(x) for x in output.flatten().tolist()]


def _prepare_input(images: np.ndarray) -> np.ndarray:
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 4:
        raise ValueError(f"Model input must have shape (N, 3, 224, 224). Got {images.shape}.")
    if images.shape[1:] != (3, 224, 224):
        raise ValueError(f"Model input must have shape (N, 3, 224, 224). Got {images.shape}.")
    if DEBUG_INFERENCE:
        logger.info(
            "ONNX input shape=%s dtype=%s min=%.4f max=%.4f",
            images.shape,
            images.dtype,
            float(images.min()),
            float(images.max()),
        )
    return images


def get_model_status() -> dict[str, object]:
    status = {
        "runtime": "onnx",
        "onnx_provider": "unknown",
        "onnx_model_exists": Path(MODEL_PATH).exists(),
        "onnx_model_path": str(MODEL_PATH),
    }
    if status["onnx_model_exists"]:
        model_path = Path(MODEL_PATH)
        status["onnx_model_size_bytes"] = model_path.stat().st_size
        status["onnx_model_modified"] = model_path.stat().st_mtime

    providers = _select_onnx_providers()
    status["onnx_provider"] = providers[0] if providers else "none"

    if not status["onnx_model_exists"]:
        status["runtime"] = "missing_model"

    return status


def benchmark(image: np.ndarray) -> dict[str, object]:
    if image is None or image.size == 0:
        raise ValueError("Benchmark image is empty.")

    result = {
        "onnx_provider": _select_onnx_providers()[0],
        "onnx_model_exists": Path(MODEL_PATH).exists(),
        "onnx_latency_ms": None,
    }

    if result["onnx_model_exists"]:
        if image.ndim == 3:
            image = np.expand_dims(image, 0)

        try:
            start = time.perf_counter()
            _predict_onnx(image)
            result["onnx_latency_ms"] = (time.perf_counter() - start) * 1000
        except Exception:
            result["onnx_latency_ms"] = None

    return result


def predict(image: np.ndarray) -> float:
    if image is None or image.size == 0:
        raise ValueError("Image is empty and cannot be used for prediction.")

    if image.ndim == 3:
        image = np.expand_dims(image, 0)

    return _predict_onnx(image)


def batch_predict(images: np.ndarray) -> list[float]:
    if images is None or images.size == 0:
        raise ValueError("No images provided for batch prediction.")

    if images.ndim == 3:
        images = np.expand_dims(images, 0)

    return _predict_onnx_batch(images)
