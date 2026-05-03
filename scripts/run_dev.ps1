$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot

Start-Process -FilePath powershell.exe -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    "$root\scripts\start_backend.ps1"
) -WorkingDirectory $root

Start-Process -FilePath powershell.exe -ArgumentList @(
    "-NoExit",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    "$root\scripts\start_frontend.ps1"
) -WorkingDirectory $root

Write-Host "Backend:  http://localhost:8001"
Write-Host "Frontend: http://localhost:8501"
