"""
Quantum circuit utilities for visualization and analysis.
"""

from backend.models.quantum_layer import QuantumCircuit


def get_circuit_summary(num_qubits: int = 4, num_layers: int = 2) -> dict:
    """Get a complete summary of the quantum circuit configuration."""
    qc = QuantumCircuit(num_qubits=num_qubits, num_layers=num_layers)
    info = qc.get_circuit_info()
    
    info["description"] = (
        f"Parameterized Quantum Circuit with {num_qubits} qubits and "
        f"{num_layers} variational layers. Uses Ry for angle encoding, "
        f"Rz + Ry for trainable rotations, and CNOT for entanglement. "
        f"Measurements via Pauli-Z expectation values."
    )
    info["disclaimer"] = (
        "Quantum circuits are simulated on classical hardware using "
        "PennyLane default.qubit simulator. No quantum speedup or "
        "quantum advantage is claimed."
    )
    
    return info
