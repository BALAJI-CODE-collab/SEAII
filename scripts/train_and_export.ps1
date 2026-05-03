$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

python training.py --epochs 5 --batch-size 32

Write-Host "Artifacts written:"
Write-Host "  models\model.pth"
Write-Host "  models\model.onnx"
