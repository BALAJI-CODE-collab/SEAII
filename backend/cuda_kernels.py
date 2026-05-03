"""Optional CUDA helpers for GPU-accelerated image feature extraction.

The app runs without CUDA. If CuPy and a CUDA-capable GPU are available, this
module uses a small CUDA kernel to compute a luminance-weighted steering signal.
"""

from __future__ import annotations

import numpy as np


try:
    import cupy as cp
except Exception:
    cp = None


CUDA_WEIGHTED_SUM_KERNEL = r"""
extern "C" __global__
void weighted_luminance(const float* image, float* partial, const int pixels) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float local = 0.0f;

    for (int i = tid; i < pixels; i += stride) {
        int base = i * 3;
        float b = image[base + 0];
        float g = image[base + 1];
        float r = image[base + 2];
        float luminance = (0.114f * b) + (0.587f * g) + (0.299f * r);
        float normalized_x = ((float)(i % 200) / 199.0f) - 0.5f;
        local += luminance * normalized_x;
    }

    partial[tid] = local;
}
"""


def is_cuda_available() -> bool:
    """Return True when CuPy can see at least one CUDA device."""
    if cp is None:
        return False

    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def cuda_weighted_luminance(image: np.ndarray) -> float:
    """Compute a steering feature with a CUDA kernel."""
    if not is_cuda_available():
        raise RuntimeError("CUDA is not available.")

    height, width, channels = image.shape
    if channels != 3:
        raise ValueError("Expected a 3-channel image.")

    pixels = height * width
    threads_per_block = 256
    blocks = min(64, (pixels + threads_per_block - 1) // threads_per_block)
    total_threads = blocks * threads_per_block

    image_gpu = cp.asarray(image, dtype=cp.float32)
    partial_gpu = cp.zeros(total_threads, dtype=cp.float32)
    kernel = cp.RawKernel(CUDA_WEIGHTED_SUM_KERNEL, "weighted_luminance")
    kernel((blocks,), (threads_per_block,), (image_gpu, partial_gpu, pixels))

    weighted_sum = float(cp.sum(partial_gpu).get())
    return weighted_sum / max(float(pixels), 1.0)
