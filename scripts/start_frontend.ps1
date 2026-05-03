$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)
python -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
