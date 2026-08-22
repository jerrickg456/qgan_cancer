"""Quantum circuit API endpoints."""

import math
from typing import Optional

import torch
from fastapi import APIRouter
from pydantic import BaseModel

from backend.config import get_config
from backend.models.quantum_utils import get_circuit_summary

router = APIRouter()


class QuantumRunRequest(BaseModel):
    class_label: int = 0
    seed: Optional[int] = None
    num_qubits: Optional[int] = None
    num_layers: Optional[int] = None


@router.get("/quantum/circuit")
async def get_quantum_circuit():
    """Get quantum circuit information and visualization."""
    config = get_config()
    
    circuit_info = get_circuit_summary(
        num_qubits=config.num_qubits,
        num_layers=config.quantum_layers,
    )
    
    circuit_info["config"] = {
        "num_qubits": config.num_qubits,
        "num_layers": config.quantum_layers,
        "backend": config.quantum_backend,
        "enabled": config.quantum_enabled,
    }
    
    return circuit_info


@router.post("/quantum/run")
async def run_quantum_circuit(request: QuantumRunRequest):
    """
    Actually execute the quantum circuit with real PennyLane simulation.
    
    Returns real quantum measurements, input angles, and conditioning vectors.
    """
    config = get_config()
    
    num_qubits = request.num_qubits or config.num_qubits
    num_layers = request.num_layers or config.quantum_layers
    
    from backend.models.quantum_layer import QuantumFeatureLayer
    
    # Build the quantum layer
    quantum_layer = QuantumFeatureLayer(
        latent_dim=config.latent_dim,
        class_emb_dim=config.class_embedding_dim,
        num_classes=config.num_classes,
        num_qubits=num_qubits,
        num_layers=num_layers,
        conditioning_dim=config.conditioning_dim,
    )
    quantum_layer.eval()
    
    # Set seed for reproducibility
    if request.seed is not None:
        torch.manual_seed(request.seed)
    
    # Generate random latent vector
    z = torch.randn(1, config.latent_dim)
    labels = torch.tensor([request.class_label])
    
    # Run through quantum circuit and get intermediate features
    with torch.no_grad():
        features = quantum_layer.get_quantum_features(z, labels)
        conditioning = quantum_layer(z, labels)
    
    # Get the raw quantum weights for display
    weights = quantum_layer.quantum_weights.detach().cpu().numpy()
    weight_info = []
    for layer in range(num_layers):
        layer_weights = {
            "layer": layer,
            "rz_params": weights[layer, :, 0].tolist(),
            "ry_params": weights[layer, :, 1].tolist(),
        }
        weight_info.append(layer_weights)
    
    # Compute Bloch sphere coordinates from measurements
    measurements = features["quantum_measurements"]
    bloch_spheres = []
    for i, z_exp in enumerate(measurements):
        # z_exp = <Z> = cos(theta) where theta is polar angle
        theta = math.acos(max(-1, min(1, z_exp)))
        # phi is unknown from Z measurement alone, use angle input as proxy
        phi = features["input_angles"][i] if i < len(features["input_angles"]) else 0
        bloch_spheres.append({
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
        "num_qubits": num_qubits,
        "num_layers": num_layers,
        "class_label": request.class_label,
        "class_name": "benign" if request.class_label == 0 else "malignant",
        "input_angles": [round(a, 6) for a in features["input_angles"]],
        "quantum_measurements": [round(m, 6) for m in features["quantum_measurements"]],
        "bloch_spheres": bloch_spheres,
        "conditioning_vector_norm": round(features["conditioning_vector_norm"], 6),
        "conditioning_dim": config.conditioning_dim,
        "quantum_weights": weight_info,
        "disclaimer": (
            "Quantum circuit executed on PennyLane default.qubit simulator. "
            "Real quantum computation via simulated parameterized quantum circuit."
        ),
    }
