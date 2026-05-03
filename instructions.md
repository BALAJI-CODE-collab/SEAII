# Self-Driving Steering App Instructions

This workspace now runs steering-angle inference through FastAPI and local ONNX
Runtime. Triton is intentionally not part of the runtime path because Triton
24.01 cannot load the current ONNX IR 10 export, while ONNX Runtime can.

## Start Locally

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
powershell -ExecutionPolicy Bypass -File scripts\start_frontend.ps1
```

Backend:

```text
http://localhost:8001
```

Frontend:

```text
http://localhost:8501
```

## Check The Backend

```powershell
Invoke-RestMethod http://localhost:8001/health
Invoke-RestMethod http://localhost:8001/model/status
Invoke-RestMethod http://localhost:8001/dataset/status
```

Expected model runtime is `onnx` when `models/model.onnx` exists.

## Train Or Export

```powershell
python training.py --epochs 5 --batch-size 32
```

For a quick smoke export:

```powershell
python scripts\export_onnx_compatible.py
```

Artifacts:

```text
models/model.pth
models/model.onnx
```
