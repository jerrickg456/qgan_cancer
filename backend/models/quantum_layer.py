"""
Quantum Feature Layer using PennyLane + PyTorch.

Implements a differentiable parameterized quantum circuit (PQC) that transforms
classical latent features into quantum-enhanced representations.

Pipeline:
    z (latent) + class_embedding
        → Classical Projection (nn.Linear → num_qubits features)
        → Normalize to rotation angles [0, π]
        → Angle Encoding (Ry per qubit)
        → Variational layers (Rz trainable + CNOT entanglement + Ry trainable)
        → Pauli-Z expectation measurements
        → Output projection (nn.Linear → conditioning_dim)

Terminology: "simulated hybrid quantum-classical learning"
Quantum circuits are simulated on classical hardware via PennyLane default.qubit.
No quantum speedup or quantum advantage is claimed.
"""

import math
from typing import Optional

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class QuantumCircuit:
    """
    PennyLane quantum circuit wrapper.
    
    Builds a differentiable QNode with configurable qubits, layers, and gates.
    """

    def __init__(
        self,
        num_qubits: int = 4,
        num_layers: int = 2,
        backend: str = "default.qubit",
        diff_method: str = "backprop",
    ):
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        
        # Create PennyLane device
        self.dev = qml.device(backend, wires=num_qubits)
        
        # Build QNode with torch interface for differentiable training
        self.qnode = qml.QNode(
            self._circuit,
            self.dev,
            interface="torch",
            diff_method=diff_method,
        )
        
        # Track gate info for visualization
        self._gate_info = {
            "num_qubits": num_qubits,
            "num_layers": num_layers,
            "gates": [],
        }
    
    def _circuit(self, inputs: torch.Tensor, weights: torch.Tensor):
        """
        Parameterized quantum circuit.
        
        Args:
            inputs: (num_qubits,) — rotation angles from classical projection
            weights: (num_layers, num_qubits, 2) — trainable Rz and Ry parameters
        
        Circuit structure per layer:
            q0 ──Ry(x0)──Rz(θ0)──●────Ry(φ0)──
                                 │
            q1 ──Ry(x1)──Rz(θ1)──X────Ry(φ1)──
            
            q2 ──Ry(x2)──Rz(θ2)──●────Ry(φ2)──
                                 │
            q3 ──Ry(x3)──Rz(θ3)──X────Ry(φ3)──
        
        Measurements: ⟨Z⟩ on each qubit
        """
        # Angle encoding layer — encode classical features as Ry rotations
        for i in range(self.num_qubits):
            qml.RY(inputs[..., i], wires=i)
        
        # Variational layers
        for layer in range(self.num_layers):
            # Trainable Rz rotations
            for i in range(self.num_qubits):
                qml.RZ(weights[layer, i, 0], wires=i)
            
            # CNOT entanglement (nearest-neighbor pairs)
            for i in range(0, self.num_qubits - 1, 2):
                qml.CNOT(wires=[i, i + 1])
            
            # Additional entanglement for odd-even connectivity (if >2 qubits)
            if self.num_qubits > 2 and layer > 0:
                for i in range(1, self.num_qubits - 1, 2):
                    qml.CNOT(wires=[i, i + 1])
            
            # Trainable Ry rotations
            for i in range(self.num_qubits):
                qml.RY(weights[layer, i, 1], wires=i)
        
        # Measure Pauli-Z expectation on each qubit
        return [qml.expval(qml.PauliZ(i)) for i in range(self.num_qubits)]
    
    def get_circuit_info(self) -> dict:
        """
        Get information about the quantum circuit for visualization.
        
        Returns gate counts, depth, and ASCII representation.
        """
        # Count gates
        n_ry_encoding = self.num_qubits
        n_rz = self.num_qubits * self.num_layers
        n_ry_trainable = self.num_qubits * self.num_layers
        n_cnot_primary = (self.num_qubits // 2) * self.num_layers
        n_cnot_secondary = max(0, ((self.num_qubits - 1) // 2)) * max(0, self.num_layers - 1)
        n_cnot = n_cnot_primary + n_cnot_secondary
        n_measurements = self.num_qubits
        
        total_params = n_rz + n_ry_trainable  # Trainable parameters
        
        return {
            "num_qubits": self.num_qubits,
            "num_layers": self.num_layers,
            "gate_counts": {
                "Ry (encoding)": n_ry_encoding,
                "Rz (trainable)": n_rz,
                "Ry (trainable)": n_ry_trainable,
                "CNOT": n_cnot,
            },
            "total_gates": n_ry_encoding + n_rz + n_ry_trainable + n_cnot,
            "total_trainable_params": total_params,
            "measurements": f"{n_measurements}× ⟨Z⟩",
            "circuit_depth": 1 + 3 * self.num_layers,  # Approximate
            "ascii_diagram": self._ascii_diagram(),
        }
    
    def _ascii_diagram(self) -> str:
        """Generate ASCII representation of the quantum circuit."""
        lines = []
        
        for q in range(self.num_qubits):
            line = f"q{q} ──Ry(x{q})"
            
            for layer in range(self.num_layers):
                line += f"──Rz(θ{layer},{q})"
                
                # CNOT indicators
                if layer == 0 or (layer > 0):
                    if q % 2 == 0 and q + 1 < self.num_qubits:
                        line += "──●"
                    elif q % 2 == 1:
                        line += "──X"
                    else:
                        line += "───"
                
                line += f"──Ry(φ{layer},{q})"
            
            line += "──⟨Z⟩"
            lines.append(line)
            
            # Add entanglement connector
            if q % 2 == 0 and q + 1 < self.num_qubits:
                spacer = " " * (len(f"q{q} ──Ry(x{q})") + len(f"──Rz(θ0,{q})"))
                lines.append(spacer + "  │")
        
        return "\n".join(lines)


def _apply_single(state: torch.Tensor, gate: torch.Tensor, wire: int) -> torch.Tensor:
    """Apply a 2x2 gate (shape (2,2) or batched (B,2,2)) to ``wire`` of a (B,2,...,2) state."""
    axis = wire + 1
    state = state.movedim(axis, -1)
    if gate.dim() == 2:
        state = state @ gate.transpose(0, 1)
    else:
        shape = state.shape
        flat = state.reshape(shape[0], -1, 2)
        flat = torch.bmm(flat, gate.transpose(1, 2))
        state = flat.reshape(shape)
    return state.movedim(-1, axis)


def _apply_cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """CNOT on a (B,2,...,2) state: flip ``target`` where ``control`` is |1>."""
    c_axis, t_axis = control + 1, target + 1
    zero = state.select(c_axis, 0)
    one = state.select(c_axis, 1).flip(t_axis - (1 if t_axis > c_axis else 0))
    return torch.stack([zero, one], dim=c_axis)


def torch_statevector_expvals(
    angles: torch.Tensor, weights: torch.Tensor, num_qubits: int, num_layers: int
) -> torch.Tensor:
    """Exact, batched, differentiable simulation of :meth:`QuantumCircuit._circuit`.

    Implements exactly the same gate sequence as the PennyLane QNode (Ry angle
    encoding → per layer Rz, CNOT pairs, [odd CNOTs], Ry → ⟨Z⟩ per wire) as a
    complex state-vector in PyTorch, so it runs on the GPU for a whole batch at
    once. ``tests/test_models.py`` checks it against PennyLane's default.qubit.
    """
    batch = angles.shape[0]
    real_dtype = torch.float32
    angles = angles.to(real_dtype)
    weights = weights.to(device=angles.device, dtype=real_dtype)
    cdtype = torch.complex64
    state = torch.zeros((batch,) + (2,) * num_qubits, dtype=cdtype, device=angles.device)
    state.view(batch, -1)[:, 0] = 1.0

    def ry(theta):
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        row0 = torch.stack([c, -s], dim=-1)
        row1 = torch.stack([s, c], dim=-1)
        return torch.stack([row0, row1], dim=-2).to(cdtype)

    def rz(phi):
        zero = torch.zeros_like(phi)
        e_minus = torch.polar(torch.ones_like(phi), -phi / 2)
        e_plus = torch.polar(torch.ones_like(phi), phi / 2)
        row0 = torch.stack([e_minus, zero.to(cdtype)], dim=-1)
        row1 = torch.stack([zero.to(cdtype), e_plus], dim=-1)
        return torch.stack([row0, row1], dim=-2)

    for i in range(num_qubits):
        state = _apply_single(state, ry(angles[:, i]), i)
    for layer in range(num_layers):
        for i in range(num_qubits):
            state = _apply_single(state, rz(weights[layer, i, 0]), i)
        for i in range(0, num_qubits - 1, 2):
            state = _apply_cnot(state, i, i + 1)
        if num_qubits > 2 and layer > 0:
            for i in range(1, num_qubits - 1, 2):
                state = _apply_cnot(state, i, i + 1)
        for i in range(num_qubits):
            state = _apply_single(state, ry(weights[layer, i, 1]), i)

    probs = (state.real ** 2 + state.imag ** 2)
    expvals = []
    for i in range(num_qubits):
        p = probs.movedim(i + 1, 1).reshape(batch, 2, -1).sum(-1)
        expvals.append(p[:, 0] - p[:, 1])
    return torch.stack(expvals, dim=-1)


class QuantumFeatureLayer(nn.Module):
    """
    Quantum Feature Layer — PyTorch nn.Module.
    
    Transforms classical latent features into quantum-enhanced representations
    using a parameterized quantum circuit.
    
    Input pipeline:
        z (latent_dim) + class_embedding (class_emb_dim)
            → nn.Linear → num_qubits features
            → normalize to [0, π]
            → PQC (Ry encoding + Rz/Ry variational + CNOT entanglement)
            → num_qubits Pauli-Z expectations ∈ [-1, 1]
            → nn.Linear → conditioning_dim
    """

    def __init__(
        self,
        latent_dim: int = 64,
        class_emb_dim: int = 16,
        num_classes: int = 2,
        num_qubits: int = 4,
        num_layers: int = 2,
        conditioning_dim: int = 128,
        backend: str = "default.qubit",
        diff_method: str = "backprop",
        simulator: str = "torch",
    ):
        super().__init__()
        
        if simulator not in ("torch", "pennylane"):
            raise ValueError("simulator must be 'torch' or 'pennylane'")
        self.simulator = simulator
        self.latent_dim = latent_dim
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.conditioning_dim = conditioning_dim
        
        # Class embedding
        self.class_embedding = nn.Embedding(num_classes, class_emb_dim)
        
        # Classical projection: (latent_dim + class_emb_dim) → num_qubits
        self.input_projection = nn.Sequential(
            nn.Linear(latent_dim + class_emb_dim, 32),
            nn.SiLU(),
            nn.Linear(32, num_qubits),
        )
        
        # Quantum circuit
        self.qc = QuantumCircuit(num_qubits, num_layers, backend, diff_method)
        
        # Trainable quantum weights: (num_layers, num_qubits, 2) for Rz and Ry
        self.quantum_weights = nn.Parameter(
            torch.randn(num_layers, num_qubits, 2) * 0.1
        )
        
        # Output projection: num_qubits → conditioning_dim
        self.output_projection = nn.Sequential(
            nn.Linear(num_qubits, 64),
            nn.SiLU(),
            nn.Linear(64, conditioning_dim),
        )
    
    @torch.autocast(device_type="cuda", enabled=False)
    def forward(
        self,
        z: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through the quantum feature layer.
        
        Args:
            z: (batch, latent_dim) — random latent vector
            class_labels: (batch,) — integer class labels
        
        Returns:
            (batch, conditioning_dim) — quantum-enhanced conditioning vector
        """
        z = z.float()
        class_labels = class_labels.long()
        batch_size = z.shape[0]
        
        # Class embedding
        class_emb = self.class_embedding(class_labels).float()  # (batch, class_emb_dim)
        
        # Concatenate and project
        combined = torch.cat([z, class_emb], dim=1)  # (batch, latent_dim + class_emb_dim)
        projected = self.input_projection(combined)    # (batch, num_qubits)
        
        # Normalize to [0, π] for angle encoding
        angles = torch.sigmoid(projected) * math.pi    # (batch, num_qubits)
        
        quantum_features = self.measure(angles)  # (batch, num_qubits)
        
        # Project to conditioning dimension
        conditioning = self.output_projection(quantum_features)  # (batch, conditioning_dim)
        
        return conditioning
    
    def measure(self, angles: torch.Tensor) -> torch.Tensor:
        """Pauli-Z expectations for a batch of encoding angles."""
        if self.simulator == "torch":
            return torch_statevector_expvals(
                angles, self.quantum_weights, self.num_qubits, self.num_layers
            )
        # PennyLane parameter broadcasting: one QNode call for the whole batch.
        result = self.qc.qnode(angles.cpu(), self.quantum_weights.cpu())
        return torch.stack(list(result), dim=-1).float().to(angles.device)

    def get_quantum_features(
        self,
        z: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> dict:
        """
        Get intermediate quantum information for visualization.
        
        Returns raw angles, quantum measurements, and final conditioning.
        """
        class_emb = self.class_embedding(class_labels)
        combined = torch.cat([z, class_emb], dim=1)
        projected = self.input_projection(combined)
        angles = torch.sigmoid(projected) * math.pi
        
        # Single sample for visualization
        result = self.qc.qnode(angles[0], self.quantum_weights)
        quantum_out = torch.stack(result).float()
        conditioning = self.output_projection(quantum_out.unsqueeze(0))
        
        torch_out = torch_statevector_expvals(
            angles[:1].detach().cpu(), self.quantum_weights.detach().cpu(),
            self.num_qubits, self.num_layers,
        )[0]
        return {
            "input_angles": angles[0].detach().cpu().numpy().tolist(),
            "quantum_measurements": quantum_out.detach().cpu().numpy().tolist(),
            "torch_simulator_measurements": torch_out.numpy().tolist(),
            "simulator_max_abs_difference": float((torch_out - quantum_out.detach().cpu()).abs().max()),
            "conditioning_vector_norm": conditioning.norm().item(),
            "circuit_info": self.qc.get_circuit_info(),
        }


class ClassicalFeatureLayer(nn.Module):
    """
    Classical equivalent of QuantumFeatureLayer for ablation comparison.
    
    Replaces the quantum circuit with a classical MLP of similar parameter count,
    keeping all other components identical.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        class_emb_dim: int = 16,
        num_classes: int = 2,
        num_qubits: int = 4,
        num_layers: int = 2,
        conditioning_dim: int = 128,
    ):
        super().__init__()
        
        self.class_embedding = nn.Embedding(num_classes, class_emb_dim)
        
        # Same input projection
        self.input_projection = nn.Sequential(
            nn.Linear(latent_dim + class_emb_dim, 32),
            nn.SiLU(),
            nn.Linear(32, num_qubits),
        )
        
        # Classical MLP replacing quantum circuit
        # Match approximate parameter count: num_layers * num_qubits * 2 trainable params
        hidden = max(num_qubits * 2, 16)
        classical_layers = []
        in_dim = num_qubits
        for _ in range(num_layers):
            classical_layers.extend([
                nn.Linear(in_dim, hidden),
                nn.Tanh(),  # Output in [-1, 1] like Pauli-Z expectations
            ])
            in_dim = hidden
        classical_layers.append(nn.Linear(in_dim, num_qubits))
        classical_layers.append(nn.Tanh())  # Bound to [-1, 1]
        
        self.classical_transform = nn.Sequential(*classical_layers)
        
        # Same output projection
        self.output_projection = nn.Sequential(
            nn.Linear(num_qubits, 64),
            nn.SiLU(),
            nn.Linear(64, conditioning_dim),
        )
    
    def forward(
        self,
        z: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through classical feature layer."""
        class_emb = self.class_embedding(class_labels)
        combined = torch.cat([z, class_emb], dim=1)
        projected = self.input_projection(combined)
        
        # Classical transform instead of quantum circuit
        features = self.classical_transform(projected)
        
        conditioning = self.output_projection(features)
        return conditioning
