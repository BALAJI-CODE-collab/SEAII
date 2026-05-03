# Self-Driving Car Steering Angle ML System

This is an end-to-end production-style machine learning system converted from a
Streamlit self-driving car demo.

Flow:

```text
Streamlit frontend -> FastAPI backend -> ONNX Runtime -> steering angle JSON + explanation
```

The backend now runs inference directly with ONNX Runtime. Triton has been
removed from the runtime path because Triton 24.01 only supports ONNX IR through
version 9, while the current PyTorch/ONNX export stack produces IR 10 models that
ONNX Runtime loads natively.

If no ONNX model exists, the API reports the model as unavailable.

## Structure

```text
frontend/
  streamlit_app.py

backend/
  main.py
  model.py
  preprocessing.py
  llm.py
  config.py
  datasets.py

models/
  model.pth
  model.onnx

data/
  IMG/
  driving_log.csv

training.py
Dockerfile
Dockerfile.frontend
docker-compose.yml
requirements.txt
```

## Dataset

Use the Udacity Self Driving Car Behavioral Cloning dataset from Kaggle:

```text
https://www.kaggle.com/datasets/andy8744/udacity-self-driving-car-behavioural-cloning
```

Expected local layout:

```text
data/
  IMG/
    center_*.jpg
  driving_log.csv
```

Backend endpoints:

- `POST /predict` for single-image steering predictions
- `POST /predict/batch` for batch image inference
- `GET /benchmark` for ONNX Runtime latency metrics

Download helper:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_dataset.ps1
```

This requires a Kaggle API token at:

```text
%USERPROFILE%\.kaggle\kaggle.json
```

Or set environment variables instead:

```powershell
$env:KAGGLE_USERNAME="your_username"
$env:KAGGLE_KEY="your_key"
python .\scripts\download_dataset.py
```

The backend checks that `data/` is larger than `500 MB` and less than `800 MB`:

```powershell
Invoke-RestMethod http://localhost:8001/dataset/status
```

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
powershell -ExecutionPolicy Bypass -File scripts\start_frontend.ps1
```

Open:

```text
http://localhost:8501
```

The Streamlit UI supports:

- single-image prediction
- batch image upload and batch inference
- ONNX Runtime benchmark reporting

## Train + Export

Train on GPU automatically when CUDA is available:

```powershell
python training.py --epochs 5 --batch-size 32
```

If you only need to re-export ONNX without retraining:

```powershell
python scripts\export_onnx_compatible.py
```

Helper:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\train_and_export.ps1
```

Quick smoke training:

```powershell
python training.py --epochs 1 --batch-size 16 --max-samples 512
```

Outputs:

```text
models/model.pth
models/model.onnx
```

## Run Backend

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Health:

```powershell
Invoke-RestMethod http://localhost:8001/health
Invoke-RestMethod http://localhost:8001/model/status
```

## Run Frontend

```powershell
python -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## LLM Explanation

The backend returns:

```json
{
  "steering_angle": 0.32,
  "explanation": "Vehicle is slightly steering right based on the predicted lane geometry and road image features.",
  "runtime": "onnx",
  "model_backend": "onnx"
}
```

Hugging Face Transformers support is included. To enable text generation with a
local or downloadable model:

```powershell
$env:ENABLE_LLM_GENERATION="true"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Without that flag, the app uses a deterministic explanation template.

## Docker Backend

Build:

```powershell
docker build -t steering-backend:latest .
```

Run:

```powershell
docker run --rm -p 8001:8001 steering-backend:latest
```

## Docker Compose

Build and run frontend and backend together:

```powershell
docker compose up --build
```

Then open:

```text
http://localhost:8501
```

## Local Helper

Start frontend and backend together:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_dev.ps1
```

## Smoke Test

With the backend running:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\smoke_test.ps1
```
