$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "Checking backend health..."
Invoke-RestMethod http://127.0.0.1:8001/health

Write-Host "Checking model status..."
Invoke-RestMethod http://127.0.0.1:8001/model/status

Write-Host "Checking dataset status..."
Invoke-RestMethod http://127.0.0.1:8001/dataset/status

Write-Host "Sending synthetic image to /predict..."
python -c "import cv2, numpy as np, requests; img=np.zeros((120,220,3), dtype=np.uint8); img[:,110:,:]=255; ok, buf=cv2.imencode('.jpg', img); r=requests.post('http://127.0.0.1:8001/predict', files={'file': ('road.jpg', buf.tobytes(), 'image/jpeg')}, timeout=20); print(r.status_code); print(r.text); r.raise_for_status()"
