"""Export the steering model to ONNX Runtime format."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training import SteeringCNN, IMAGE_SIZE
MODELS_DIR = ROOT / "models"


def main() -> None:
    model = SteeringCNN().cpu().eval()
    pth_path = MODELS_DIR / "model.pth"
    if pth_path.exists():
        model.load_state_dict(torch.load(pth_path, map_location="cpu"))
        print(f"Loaded weights from {pth_path}")
    else:
        print(f"Warning: {pth_path} not found. Exporting randomly initialized model.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    onnx_path = MODELS_DIR / "model.onnx"

    dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["steering_angle"],
        dynamic_axes={"input": {0: "batch"}, "steering_angle": {0: "batch"}},
        opset_version=12,
        do_constant_folding=True,
        external_data=False,
    )

    print(f"Exported {onnx_path}")


if __name__ == "__main__":
    main()
