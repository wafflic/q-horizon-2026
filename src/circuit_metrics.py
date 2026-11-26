"""
Circuit metric authority for Q//Horizon 2026.
Decomposes EVERY circuit INCLUDING state preparation to a documented elementary gate set.

Gate set: {RX, RY, RZ, CNOT} (all single-qubit rotations + CNOT)
Connectivity: all-to-all on simulator (default.qubit) — no SWAP overhead.
Verification: decomposed_ok flag confirms no unexpanded embedding/state-prep ops remain.

AngleEmbedding (rotation="Y") -> RY on each qubit
AngleEmbedding (rotation="X") -> RX on each qubit
AngleEmbedding (rotation="Z") -> RZ on each qubit
Dense Angle (manual RY/RZ) -> already elementary
AmplitudeEmbedding -> expanded via qml.transforms.decompose (Mottonen-style state prep)
StronglyEntanglingLayers -> already CNOT + single-qubit rotations
Data Re-uploading blocks -> manual RY/RZ/CNOT sequences
"""
from dataclasses import dataclass
from typing import Any

import pennylane as qml
from pennylane import operation


# Documented elementary gate set
ELEMENTARY_GATES = {"RX", "RY", "RZ", "CNOT"}
CONNECTIVITY = "all-to-all (simulator)"


@dataclass
class CircuitMetrics:
    depth: int
    two_qubit_gates: int
    gate_inventory: dict[str, int]
    decomposed_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "two_qubit_gates": self.two_qubit_gates,
            "gate_inventory": self.gate_inventory,
            "decomposed_ok": self.decomposed_ok,
        }


def _is_elementary(op_name: str) -> bool:
    return op_name in ELEMENTARY_GATES


def _is_state_prep_or_embedding(op_name: str) -> bool:
    """Detect ops that need decomposition."""
    return op_name in {
        "AmplitudeEmbedding",
        "AngleEmbedding",
        "BasisEmbedding",
        "QubitStateVector",
        "StatePrep",
        "MottonenStatePreparation",
    }


def decompose_and_count(
    qnode: qml.QNode,
    sample_inputs: tuple,
    expand_fn: callable = None,
) -> CircuitMetrics:
    """
    Decompose circuit to elementary gates and count metrics.

    Args:
        qnode: PennyLane QNode
        sample_inputs: tuple of (x, weights) or similar to execute the circuit
        expand_fn: optional custom expansion function; defaults to qml.transforms.decompose

    Returns:
        CircuitMetrics with depth, two_qubit_gates, gate_inventory, decomposed_ok
    """
    # Use PennyLane's decompose transform
    if expand_fn is None:
        # decompose() expands AmplitudeEmbedding, AngleEmbedding, Rot, etc. to the elementary gate set
        expanded_qnode = qml.transforms.decompose(qnode, gate_set=ELEMENTARY_GATES)
    else:
        expanded_qnode = expand_fn(qnode)

    # Execute the expanded circuit and read resources (counts AFTER decomposition)
    specs = qml.specs(expanded_qnode)(*sample_inputs)
    resources = specs["resources"]
    gate_inventory = dict(resources.gate_types)
    two_qubit_count = int(resources.gate_sizes.get(2, 0))
    depth = int(resources.depth)

    # Verify decomposition: every gate must be in the elementary set
    unexpanded = [g for g in gate_inventory if g not in ELEMENTARY_GATES]
    decomposed_ok = len(unexpanded) == 0

    if not decomposed_ok:
        print(f"WARNING: Un-expanded ops remain: {set(unexpanded)}")

    return CircuitMetrics(
        depth=depth,
        two_qubit_gates=two_qubit_count,
        gate_inventory=gate_inventory,
        decomposed_ok=decomposed_ok,
    )


def verify_decomposition(metrics: CircuitMetrics) -> bool:
    """Assert that decomposition succeeded; raises if not."""
    if not metrics.decomposed_ok:
        raise AssertionError(
            f"Decomposition incomplete. Gate inventory: {metrics.gate_inventory}. "
            f"Expected only {ELEMENTARY_GATES}."
        )
    return True


# Convenience: build a metric extraction function for a given circuit builder
def make_metric_extractor(
    n_qubits: int,
    build_circuit: callable,
    weight_shapes: dict,
    diff_method: str = "backprop",
) -> callable:
    """
    Returns a function(sample_x, sample_weights) -> CircuitMetrics
    that can be used by VQCTrainer or tests.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def qnode(x, weights):
        build_circuit(x, weights)
        return qml.expval(qml.PauliZ(0))

    def extract(sample_x, sample_weights):
        return decompose_and_count(qnode, (sample_x, sample_weights))

    return extract
