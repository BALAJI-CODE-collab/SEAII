from pathlib import Path

import onnx

model_path = Path("models/model.onnx")
output_path = Path("models/model_ir9.onnx")

model = onnx.load(str(model_path))
print("input_ir", model.ir_version)
try:
    converted = onnx.version_converter.convert_version(model, 9)
    print("converted_ir", converted.ir_version)
    output_path.write_bytes(converted.SerializeToString())
    print("saved", output_path)
except Exception as exc:
    print(type(exc).__name__, exc)
