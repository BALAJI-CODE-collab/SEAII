$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "This script downloads the Kaggle Udacity behavioral cloning dataset."
Write-Host "Before running it, set KAGGLE_API_TOKEN, place access_token or kaggle.json at $env:USERPROFILE\.kaggle\, or set KAGGLE_USERNAME/KAGGLE_KEY."
Write-Host "Dataset: andy8744/udacity-self-driving-car-behavioural-cloning"

python -m pip install kaggle
python .\scripts\download_dataset.py
