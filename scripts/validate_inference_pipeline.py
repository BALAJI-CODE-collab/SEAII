"""Validate PyTorch and ONNX steering inference on the same image.

Usage:
  python scripts/validate_inference_pipeline.py --image path/to/road.jpg
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.config import MODEL_PATH, MODELS_DIR
from backend.preprocessing import preprocess
from training import SteeringCNN


def load_image_bytes(path: Path | None) -> bytes:
    if path is not None:
        return path.read_bytes()

    image = Image.new("RGB", (320, 180), color=(30, 30, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def describe_array(label: str, array: np.ndarray) -> None:
    print(
        f"{label}: shape={array.shape} dtype={array.dtype} "
        f"min={float(array.min()):.4f} max={float(array.max()):.4f}"
    )


def predict_onnx(batch: np.ndarray) -> float:
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(f"ONNX model not found at {MODEL_PATH}")

    model_size = Path(MODEL_PATH).stat().st_size
    print(f"ONNX model: {MODEL_PATH}")
    print(f"ONNX model size: {model_size:,} bytes")
    if model_size < 10 * 1024 * 1024:
        print("WARNING: model.onnx is small for ResNet18. It may be a stale CNN export.")

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    print(f"ONNX input: {session.get_inputs()[0].name} {session.get_inputs()[0].shape}")
    print(f"ONNX output: {session.get_outputs()[0].name} {session.get_outputs()[0].shape}")
    output = session.run(
        [session.get_outputs()[0].name],
        {session.get_inputs()[0].name: batch.astype(np.float32)},
    )[0]
    describe_array("ONNX raw output", np.asarray(output))
    return float(np.asarray(output).flatten()[0])


def predict_pytorch(batch: np.ndarray) -> float | None:
    pth_path = MODELS_DIR / "model.pth"
    if not pth_path.exists():
        print(f"PyTorch weights missing: {pth_path}")
        return None

    model = SteeringCNN().cpu().eval()
    try:
        state_dict = torch.load(pth_path, map_location="cpu")
        model.load_state_dict(state_dict)
    except Exception as exc:
        print(f"PyTorch load failed: {exc}")
        print("This usually means model.pth belongs to an older architecture. Retrain ResNet18.")
        return None

    with torch.no_grad():
        tensor = torch.from_numpy(batch.astype(np.float32))
        output = model(tensor).cpu().numpy()
    describe_array("PyTorch raw output", output)
    return float(output.flatten()[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=None, help="Road image to validate. Uses a synthetic image if omitted.")
    args = parser.parse_args()

    image_bytes = load_image_bytes(args.image)
    image = preprocess(image_bytes)
    describe_array("Preprocessed CHW image", image)

    batch = np.expand_dims(image, axis=0).astype(np.float32)
    describe_array("Batched model input", batch)

    torch_value = predict_pytorch(batch)
    onnx_value = predict_onnx(batch)

    print(f"PyTorch prediction: {torch_value if torch_value is not None else 'n/a'}")
    print(f"ONNX prediction: {onnx_value}")
    if torch_value is not None:
        print(f"Absolute difference: {abs(torch_value - onnx_value):.8f}")


if __name__ == "__main__":
    main()
