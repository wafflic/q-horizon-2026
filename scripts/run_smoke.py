#!/usr/bin/env python
"""
End-to-end smoke test for Q//Horizon 2026 Phase 1.
Runs: 4-qubit angle VQC, L=2, ONE seed (42), <=3 epochs, small train/val subset.
Writes one CSV row + predictions file; asserts test rows never touched.
Runtime target: <= 2 min.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vqc_trainer import VQCTrainer, _reset_registered_models


def main():
    # Isolated output directory for smoke test
    smoke_dir = Path("results/smoke")
    smoke_pred_dir = smoke_dir / "predictions"
    # Clean previous run
    if smoke_dir.exists():
        import shutil
        shutil.rmtree(smoke_dir)
    smoke_pred_dir.mkdir(parents=True, exist_ok=True)

    # Set isolated output directories
    from vqc_trainer import set_output_dirs
    set_output_dirs(results_dir=smoke_dir, predictions_dir=smoke_pred_dir)

    _reset_registered_models()

    print("Loading data...")
    data = np.load("data/processed/data_splits.npz", allow_pickle=True)

    # Use SMALL subset for smoke: first 200 train, 50 val
    X_train = data["X_train_std"][:200]
    y_train = data["y_train"][:200]
    X_val = data["X_val_std"][:50]
    y_val = data["y_val"][:50]
    X_test = data["X_test_std"][:, :4]  # only first 4 features for 4q angle
    y_test = data["y_test"]

    # For 4-qubit angle, use only first 4 features
    X_train = X_train[:, :4]
    X_val = X_val[:, :4]

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape} (NOT evaluated)")

    # 4-qubit angle VQC, L=2
    n_qubits = 4
    n_features = 4  # use first 4 features
    layers = 2

    def build_circuit(x, weights):
        import pennylane as qml
        qml.AngleEmbedding(features=x, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights=weights["weights"], wires=range(n_qubits))

    weight_shapes = {"weights": (layers, n_qubits, 3)}

    trainer = VQCTrainer(
        n_qubits=n_qubits,
        build_circuit=build_circuit,
        model_name="smoke_angle_L2",
        model_type="quantum",
        encoding="angle",
        num_features=n_features,
        layers=layers,
        weight_shapes=weight_shapes,
    )

    print("Training (seed=42, max_epochs=3)...")
    t0 = time.perf_counter()
    metrics = trainer.run_seed(
        seed=42,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        final=False,  # LEAKAGE GUARD: test NOT evaluated
        max_epochs=3,
    )
    elapsed = time.perf_counter() - t0

    print(f"Done in {elapsed:.1f}s")
    print(f"Metrics: {metrics}")

    # Assertions
    assert metrics["model_name"] == "smoke_angle_L2"
    assert metrics["seed"] == 42
    assert metrics["qubits"] == 4
    assert metrics["layers"] == 2
    assert metrics["val_f1"] >= 0
    assert metrics["test_acc"] == ""  # NOT evaluated
    assert metrics["test_f1"] == ""
    assert metrics["test_roc_auc"] == ""
    assert metrics["train_time_sec"] > 0

    # Check CSV written (isolated)
    csv_path = smoke_dir / "metrics.csv"
    assert csv_path.exists(), "Metrics CSV not written"
    with open(csv_path) as f:
        lines = f.readlines()
    assert len(lines) == 2, f"Expected header + 1 row, got {len(lines)} lines"
    print(f"CSV row: {lines[1].strip()}")

    # Check predictions NOT written (since final=False) - isolated
    pred_path = smoke_pred_dir / "smoke_angle_L2_seed42.npy"
    assert not pred_path.exists(), f"Predictions written despite final=False: {pred_path}"

    print("\nSmoke test PASSED")
    print(f"  - Training completed in {elapsed:.1f}s (target <= 120s)")
    print(f"  - CSV row written with val_f1={metrics['val_f1']:.4f}")
    print(f"  - Test set correctly NOT evaluated (leakage guard)")
    print(f"  - No predictions file written")

    # Final run with final=True to verify predictions work
    print("\n--- Verifying final=True works ---")
    _reset_registered_models()
    from vqc_trainer import set_output_dirs
    set_output_dirs(results_dir=smoke_dir, predictions_dir=smoke_pred_dir)
    trainer2 = VQCTrainer(
        n_qubits=n_qubits,
        build_circuit=build_circuit,
        model_name="smoke_angle_L2_final",
        model_type="quantum",
        encoding="angle",
        num_features=n_features,
        layers=layers,
        weight_shapes=weight_shapes,
    )
    metrics2 = trainer2.run_seed(
        seed=42,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test[:10],  # tiny test subset
        y_test=y_test[:10],
        final=True,
    )
    assert metrics2["test_acc"] != ""
    assert metrics2["test_f1"] != ""
    assert metrics2["test_roc_auc"] != ""
    pred_path2 = smoke_pred_dir / "smoke_angle_L2_final_seed42.npy"
    assert pred_path2.exists()
    probs = np.load(pred_path2)
    assert probs.shape == (10,)
    print("final=True correctly evaluates test and writes predictions")

    print("\n=== ALL SMOKE CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
