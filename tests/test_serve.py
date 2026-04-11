import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from anima_dalmatian.serve import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_info_endpoint(client: TestClient):
    response = client.get("/info")
    assert response.status_code == 200
    data = response.json()
    assert data["module"] == "DALMATIAN"
    assert "verification" in data


def test_generate_endpoint_returns_plan(client: TestClient):
    payload = {
        "image_id": "unit",
        "width": 640,
        "height": 480,
        "objects": [
            {"bbox": [10, 10, 30, 30], "label": "car"},
        ],
        "detections": [
            {"bbox": [11, 11, 31, 31], "label": "car", "score": 0.95},
        ],
        "embeddings": {"0": [0.1, 0.2, 0.3]},
    }
    response = client.post("/generate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["image_id"] == "unit"
    assert "plan" in body
    assert "global_prompt" in body["plan"]
