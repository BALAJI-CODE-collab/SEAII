from fastapi.testclient import TestClient
import numpy as np

from backend.main import app
from backend.model import batch_predict, predict


client = TestClient(app)


def test_health_reports_onnx_runtime():
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["runtime"] in {"onnx", "missing_model"}
    assert "triton_available" not in body


def test_model_status_is_onnx_only():
    response = client.get("/model/status")

    assert response.status_code == 200
    body = response.json()
    assert "onnx_model_exists" in body
    assert "triton_url" not in body
    assert "triton_available" not in body


def test_onnx_prediction_output_conversion():
    image = np.zeros((3, 224, 224), dtype=np.float32)
    batch = np.zeros((2, 3, 224, 224), dtype=np.float32)

    assert isinstance(predict(image), float)
    assert len(batch_predict(batch)) == 2
