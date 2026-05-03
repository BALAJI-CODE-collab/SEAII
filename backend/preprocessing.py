import logging
import os

import cv2
import numpy as np
from .config import IMAGE_SIZE

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
DEBUG_INFERENCE = os.getenv("DEBUG_INFERENCE", "false").lower() == "true"


def _debug_range(label: str, image: np.ndarray) -> None:
    if DEBUG_INFERENCE:
        logger.info(
            "%s shape=%s dtype=%s min=%.4f max=%.4f",
            label,
            image.shape,
            image.dtype,
            float(image.min()),
            float(image.max()),
        )


def preprocess(image_bytes: bytes) -> np.ndarray:
    """Decode, resize, normalize and reformat an input image for model inference."""
    if not image_bytes:
        raise ValueError("Uploaded image is empty.")

    data = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Uploaded file is not a valid image.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    _debug_range("preprocess before normalization", image)
    image = np.transpose(image, (2, 0, 1))
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    _debug_range("preprocess after normalization", image)
    return image
