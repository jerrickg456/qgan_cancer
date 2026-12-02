"""Quantum circuit API — inspect and execute the 4-qubit PQC conditioner."""

from __future__ import annotations

import math
from typing import Optional

import torch
from fastapi import APIRouter
from pydantic import BaseModel

from backend.api import registry
from backend.config import get_config
from backend.models.quantum_utils import get_circuit_summary

router = APIRouter()


class QuantumRunRequest(BaseModel):
    class_label: int = 0
    seed: Optional[int] = None
    use_trained: bool = True


@router.get("/quantum/circuit")
def get_quantum_circuit():
    """Circuit structure, gate counts and ASCII diagram."""
    config = get_config()
    info = get_circuit_summary(num_qubits=config.num_qubits, num_layers=config.quantum_layers)
    info["config"] = {
        "num_qubits": config.num_qubits,
        "num_layers": config.quantum_layers,
        "backend": config.quantum_backend,
        "diff_method": config.quantum_diff_method,
        "enabled": config.quantum_enabled,
        "conditioning_dim": config.conditioning_dim,
        "latent_dim": config.latent_dim,
    }
    info["trained_checkpoint"] = (
        registry.to_project_relative(registry.diffusion_checkpoint("quantum"))
        if registry.diffusion_checkpoint("quantum").is_file() else None
    )
    return info


@router.post("/quantum/run")
def run_quantum_circuit(request: QuantumRunRequest):
    """Execute the PQC on PennyLane's simulator.

    When a quantum diffusion checkpoint exists, the *trained* conditioner
    (input projection, circuit weights and output projection learned jointly
    with the DDPM) is used, so the measurements shown are the ones that
    actually condition image generation.
    """
    from backend.models.quantum_layer import QuantumFeatureLayer

    config = get_config()
    layer, checkpoint = (None, None)
    if request.use_trained:
        layer, checkpoint = registry.get_trained_conditioner("quantum")
    if layer is None:
        layer = QuantumFeatureLayer(
            latent_dim=config.latent_dim, class_emb_dim=config.class_embedding_dim,
            num_classes=config.num_classes, num_qubits=config.num_qubits,
            num_layers=config.quantum_layers, conditioning_dim=config.conditioning_dim,
        ).eval()

    generator = torch.Generator().manual_seed(request.seed) if request.seed is not None else None
    z = torch.randn(1, config.latent_dim, generator=generator)
    labels = torch.tensor([int(request.class_label)])

    with registry._lock, torch.no_grad():
        features = layer.get_quantum_features(z, labels)
        conditioning = layer(z, labels)[0].cpu()
        weights = layer.quantum_weights.detach().cpu().numpy()

    weight_info = [{
        "layer": index,
        "rz_params": weights[index, :, 0].tolist(),
        "ry_params": weights[index, :, 1].tolist(),
    } for index in range(weights.shape[0])]

    measurements = features["quantum_measurements"]
    bloch = []
    for i, z_exp in enumerate(measurements):
        theta = math.acos(max(-1.0, min(1.0, z_exp)))
        phi = features["input_angles"][i] if i < len(features["input_angles"]) else 0.0
        bloch.append({
            "qubit": i,
            "z_expectation": round(z_exp, 6),
            "theta": round(theta, 6),
            "phi": round(phi, 6),
            "x": round(math.sin(theta) * math.cos(phi), 6),
            "y": round(math.sin(theta) * math.sin(phi), 6),
            "z": round(math.cos(theta), 6),
        })

    return {
        "status": "executed",
        "backend": config.quantum_backend,
        "num_qubits": config.num_qubits,
        "num_layers": config.quantum_layers,
        "class_label": int(request.class_label),
        "class_name": registry.CLASS_NAMES[int(request.class_label)],
        "trained": checkpoint is not None,
        "checkpoint": registry.to_project_relative(checkpoint) if checkpoint else None,
        "input_angles": [round(a, 6) for a in features["input_angles"]],
        "quantum_measurements": [round(m, 6) for m in measurements],
        "bloch_spheres": bloch,
        "conditioning_vector": [round(v, 5) for v in conditioning.tolist()],
        "conditioning_vector_norm": round(features["conditioning_vector_norm"], 6),
        "conditioning_dim": config.conditioning_dim,
        "quantum_weights": weight_info,
        "disclaimer": (
            "Executed on the PennyLane default.qubit simulator (classical hardware). "
            "No quantum speedup or advantage is claimed."
        ),
    }
