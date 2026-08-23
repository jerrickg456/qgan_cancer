"""
API Integration tests using FastAPI TestClient.
"""

import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "gpu_info" in data


def test_model_status_endpoint():
    response = client.get("/api/models/status")
    assert response.status_code == 200
    data = response.json()
    assert set(data["diffusion"]) == {"quantum", "classical"}
    assert set(data["gan"]) == {"quantum", "classical", "gan_only"}
    assert set(data["gan"]["quantum"]) == {"benign", "malignant"}
    assert "classifier" in data


def test_quantum_circuit_endpoint():
    response = client.get("/api/quantum/circuit")
    assert response.status_code == 200
    data = response.json()
    assert data["num_qubits"] == 4
    assert "ascii_diagram" in data
    assert "gate_counts" in data


def test_datasets_endpoint():
    response = client.get("/api/datasets")
    assert response.status_code == 200
    data = response.json()
    assert "datasets" in data


def test_experiments_endpoint():
    response = client.get("/api/experiments")
    assert response.status_code == 200
    data = response.json()
    assert "ablation_table" in data
    assert "classifier_comparison" in data


def test_generation_requires_a_trained_checkpoint():
    response = client.post("/api/generate", json={
        "class_label": 0,
        "num_images": 1,
        "use_quantum": False,
        "use_diffusion": True,
        "use_gan": False,
        "sampling_method": "ddim",
        "seed": 42,
    })
    assert response.status_code == 409
    assert "checkpoint" in response.json()["detail"].lower()
