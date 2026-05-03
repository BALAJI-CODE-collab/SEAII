import torch
import onnx
from pathlib import Path
from training import SteeringCNN, IMAGE_SIZE

for opset in [18, 15, 14, 13, 12, 11, 10, 9]:
    model = SteeringCNN().eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    path = Path(f'temp_opset_{opset}.onnx')
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=['input'],
        output_names=['steering_angle'],
        dynamic_axes={'input': {0: 'batch'}, 'steering_angle': {0: 'batch'}},
        opset_version=opset,
    )
    m = onnx.load(str(path))
    print(opset, m.ir_version)
    path.unlink()
