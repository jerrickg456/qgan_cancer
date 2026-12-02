"""API integration tests using FastAPI's TestClient.

Checkpoint and output directories are redirected to a temporary folder so the
tests never depend on (or modify) the real trained models and generated data.
"""

import time

import pytest
from fastapi.testclient import TestClient

from backend.api import registry
from backend.api.jobs import job_manager
from backend.config import get_config
from backend.main import app

client = TestClient(app)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    config = get_config()
    monkeypatch.setattr(config, "checkpoint_dir", str(tmp_path / "checkpoints"))
    monkeypatch.setattr(config, "generation_save_dir", str(tmp_path / "generated"))
    monkeypatch.setattr(config, "results_dir", str(tmp_path / "results"))
    registry.clear_cache()
    yield tmp_path
    registry.clear_cache()


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "gpu_info" in data


def test_model_status_endpoint(isolated):
    data = client.get("/api/models/status").json()
    assert set(data["diffusion"]) == {"quantum", "classical"}
    assert set(data["gan"]) == {"quantum", "classical", "gan_only"}
    assert set(data["gan"]["quantum"]) == {"benign", "malignant"}
    assert set(data["classifiers"]) == {"C1", "C3", "C4"}
    assert data["ablations"]["C"]["ready"] == {"benign": False, "malignant": False}


def test_quantum_circuit_endpoint():
    data = client.get("/api/quantum/circuit").json()
    assert data["num_qubits"] == 4
    assert "ascii_diagram" in data


def test_quantum_run_executes_pennylane(isolated):
    response = client.post("/api/quantum/run", json={"class_label": 1, "seed": 7, "use_trained": False})
    data = response.json()
    assert response.status_code == 200
    assert len(data["quantum_measurements"]) == 4
    assert len(data["conditioning_vector"]) == get_config().conditioning_dim
    assert all(-1.0 <= m <= 1.0 for m in data["quantum_measurements"])


def test_experiments_endpoint(isolated):
    data = client.get("/api/experiments").json()
    assert {row["id"] for row in data["generation"]} >= {"A", "B", "C"}
    assert [row["id"] for row in data["classifier"]] == ["C1", "C3", "C4"]
    assert all(row["fid"] is None for row in data["generation"])


def test_generation_requires_a_trained_checkpoint(isolated):
    response = client.post("/api/generate", json={"class_label": 0, "num_images": 1, "ablation": "C", "seed": 42})
    assert response.status_code == 409
    assert "checkpoint" in response.json()["detail"].lower()


def test_classification_requires_a_trained_classifier(isolated, tmp_path):
    image_dir = tmp_path / "generated" / "C" / "benign"
    image_dir.mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (64, 64), (200, 120, 180)).save(image_dir / "x.png")
    response = client.post("/api/classify/path", json={"path": str(image_dir / "x.png")})
    assert response.status_code == 409


def test_paths_outside_project_data_are_rejected(isolated):
    response = client.post("/api/classify/path", json={"path": "C:/Windows/win.ini"})
    assert response.status_code == 403


def test_generated_listing_and_delete_guard(isolated):
    data = client.get("/api/generated").json()
    assert data["total"] == 0
    assert client.delete("/api/generated/C/benign/..%5C..%5Csecret.png").status_code in (403, 404)
    assert client.delete("/api/generated/Z/benign/a.png").status_code == 422


def test_c4_training_requires_synthetic_images(isolated):
    response = client.post("/api/train/classifier", json={"regime": "C4", "epochs": 1})
    assert response.status_code == 409
    assert "synthetic" in response.json()["detail"].lower()


def _wait(job, statuses, timeout=5.0):
    deadline = time.time() + timeout
    while job.status not in statuses and time.time() < deadline:
        time.sleep(0.02)


def test_job_manager_runs_and_cancels():
    def body(job):
        for i in range(500):
            job.check_cancelled()
            job.update(i / 5, f"step {i}")
            time.sleep(0.01)
        return "done"

    job = job_manager.submit("test", "test job", body, uses_gpu=False)
    _wait(job, {"running"})
    assert client.get(f"/api/jobs/{job.id}").json()["status"] == "running"
    client.post(f"/api/jobs/{job.id}/cancel")
    _wait(job, {"cancelled", "completed", "failed"})
    assert job.status == "cancelled"

    quick = job_manager.submit("test", "quick", lambda j: 42, uses_gpu=False)
    _wait(quick, {"completed", "failed"})
    assert quick.result == 42
