"""Tests for circuit metrics authority (src/circuit_metrics.py)."""
import numpy as np
import pennylane as qml
import torch

from src.circuit_metrics import (
    CircuitMetrics,
    decompose_and_count,
    verify_decomposition,
    ELEMENTARY_GATES,
    make_metric_extractor,
)


def test_elementary_gate_set_documented():
    """Elementary gate set is documented and matches contract."""
    assert ELEMENTARY_GATES == {"RX", "RY", "RZ", "CNOT"}


def test_angle_embedding_decomposes():
    """AngleEmbedding expands to RY rotations."""
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev)
    def circuit(x, w):
        qml.AngleEmbedding(features=x, wires=range(4), rotation="Y")
        qml.StronglyEntanglingLayers(weights=w, wires=range(4))
        return qml.expval(qml.PauliZ(0))

    weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=4)
    x = np.random.rand(4)
    w = np.random.randn(*weight_shape)

    metrics = decompose_and_count(circuit, (x, w))
    assert metrics.decomposed_ok, f"Un-expanded ops: {metrics.gate_inventory}"
    # Should have RY from AngleEmbedding
    assert "RY" in metrics.gate_inventory
    assert metrics.gate_inventory["RY"] >= 4  # at least one per qubit
    assert metrics.depth > 0
    assert metrics.two_qubit_gates > 0


def test_amplitude_embedding_decomposes():
    """AmplitudeEmbedding expands to elementary gates (Mottonen-style)."""
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev)
    def circuit(x, w):
        # AmplitudeEmbedding pads to 16 amplitudes (2^4)
        qml.AmplitudeEmbedding(features=x, wires=range(4), pad_with=0.0, normalize=True)
        qml.StronglyEntanglingLayers(weights=w, wires=range(4))
        return qml.expval(qml.PauliZ(0))

    weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=4)
    x = np.random.rand(11)  # 11 features, padded to 16
    w = np.random.randn(*weight_shape)

    metrics = decompose_and_count(circuit, (x, w))
    # AmplitudeEmbedding should be decomposed
    assert metrics.decomposed_ok, f"Un-expanded ops: {metrics.gate_inventory}"
    # Should NOT have AmplitudeEmbedding in final inventory
    assert "AmplitudeEmbedding" not in metrics.gate_inventory
    # Should have elementary gates only
    for gate in metrics.gate_inventory:
        assert gate in ELEMENTARY_GATES, f"Non-elementary gate: {gate}"
    assert metrics.depth > 0
    assert metrics.two_qubit_gates > 0  # state prep uses CNOTs


def test_dense_angle_no_embedding():
    """Manual RY/RZ dense encoding is already elementary."""
    dev = qml.device("default.qubit", wires=6)

    @qml.qnode(dev)
    def circuit(x, w):
        # Dense angle: RY on 0-5, RZ on 0-4 for features 6-10
        for q in range(6):
            qml.RY(x[q], wires=q)
        for k, q in enumerate(range(5)):
            qml.RZ(x[6 + k], wires=q)
        qml.StronglyEntanglingLayers(weights=w, wires=range(6))
        return qml.expval(qml.PauliZ(0))

    weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=6)
    x = np.random.rand(11)
    w = np.random.randn(*weight_shape)

    metrics = decompose_and_count(circuit, (x, w))
    assert metrics.decomposed_ok
    assert "RY" in metrics.gate_inventory
    assert "RZ" in metrics.gate_inventory
    assert metrics.gate_inventory["RY"] >= 6
    assert metrics.gate_inventory["RZ"] >= 5


def test_verify_decomposition_raises():
    """verify_decomposition raises if unexpanded ops remain."""
    # Create a circuit with a non-elementary op that won't decompose
    # (This is a bit contrived since decompose handles most things)
    # But we can test the function directly
    metrics_ok = CircuitMetrics(
        depth=5,
        two_qubit_gates=10,
        gate_inventory={"RY": 4, "CNOT": 10},
        decomposed_ok=True,
    )
    assert verify_decomposition(metrics_ok) is True

    metrics_bad = CircuitMetrics(
        depth=5,
        two_qubit_gates=10,
        gate_inventory={"AmplitudeEmbedding": 1, "RY": 4},
        decomposed_ok=False,
    )
    try:
        verify_decomposition(metrics_bad)
        assert False, "Should have raised"
    except AssertionError as e:
        assert "Decomposition incomplete" in str(e)


def test_make_metric_extractor():
    """make_metric_extractor returns a working extractor."""
    def build_circuit(x, weights):
        qml.AngleEmbedding(features=x, wires=range(4), rotation="Y")
        qml.StronglyEntanglingLayers(weights=weights, wires=range(4))

    extract = make_metric_extractor(
        n_qubits=4,
        build_circuit=build_circuit,
        weight_shapes={"weights": (2, 4, 3)},
    )

    x = np.random.rand(4)
    w = np.random.randn(2, 4, 3)
    metrics = extract(x, w)

    assert isinstance(metrics, CircuitMetrics)
    assert metrics.decomposed_ok
    assert metrics.depth > 0
    assert metrics.two_qubit_gates > 0


def test_qubit_limit_10():
    """All circuits must be <= 10 qubits."""
    for n_qubits in [4, 6, 8, 10]:
        def build(x, w):
            qml.AngleEmbedding(features=x, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights=w, wires=range(n_qubits))

        extract = make_metric_extractor(
            n_qubits=n_qubits,
            build_circuit=build,
            weight_shapes={"weights": (2, n_qubits, 3)},
        )
        x = np.random.rand(n_qubits)
        w = np.random.randn(2, n_qubits, 3)
        metrics = extract(x, w)
        assert metrics.decomposed_ok
        assert n_qubits <= 10

    # 11 qubits should be caught by VQCTrainer, not here
