"""Tests for shared VQC trainer (src/vqc_trainer.py)."""
import numpy as np
import pytest
import torch

from src.vqc_trainer import (
    VQCTrainer,
    _roc_auc_score,
    _reset_registered_models,
    CSV_COLUMNS,
    DECISION_THRESHOLD,
    run_classical_baseline,
    set_output_dirs,
)


def test_roc_auc_positive_class():
    """ROC-AUC uses positive class (stable=1) scores."""
    y_true = np.array([0, 0, 1, 1])
    # Perfect separation: class 1 scores higher
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    auc = _roc_auc_score(y_true, y_score)
    assert auc == 1.0
    # Reverse: should be 0
    auc_rev = _roc_auc_score(y_true, 1 - y_score)
    assert auc_rev == 0.0
    # Logits (out of [0,1]) must be rejected, not silently squashed
    logits = np.array([-2.0, -1.5, 1.5, 2.0])
    with pytest.raises(ValueError, match="probabilities in"):
        _roc_auc_score(y_true, logits)


def test_model_name_uniqueness():
    """model_name must be unique per configuration."""
    _reset_registered_models()

    def dummy_build(x, w):
        return torch.tensor(0.0)

    trainer1 = VQCTrainer(
        n_qubits=4,
        build_circuit=dummy_build,
        model_name="angle_L2",
        model_type="quantum",
        encoding="angle",
        num_features=4,
        layers=2,
        weight_shapes={"weights": (2, 4, 3)},
    )
    # Duplicate should raise
    with pytest.raises(ValueError, match="Duplicate model_name"):
        VQCTrainer(
            n_qubits=4,
            build_circuit=dummy_build,
            model_name="angle_L2",
            model_type="quantum",
            encoding="angle",
            num_features=4,
            layers=2,
            weight_shapes={"weights": (2, 4, 3)},
        )


def test_qubit_limit():
    """Qubit limit <= 10 enforced."""
    _reset_registered_models()

    def dummy_build(x, w):
        return torch.tensor(0.0)

    with pytest.raises(ValueError, match="exceeds 10-qubit limit"):
        VQCTrainer(
            n_qubits=11,
            build_circuit=dummy_build,
            model_name="too_many",
            model_type="quantum",
            encoding="angle",
            num_features=4,
            layers=2,
            weight_shapes={"weights": (2, 11, 3)},
        )


def test_csv_columns_exact():
    """CSV columns exactly match contract."""
    expected = [
        "model_name", "model_type", "encoding", "qubits", "num_features",
        "layers", "trainable_params", "circuit_depth", "two_qubit_gates",
        "train_time_sec", "seed", "val_f1", "test_acc", "test_f1", "test_roc_auc"
    ]
    assert CSV_COLUMNS == expected


def test_leakage_guard_default():
    """Test evaluation only happens when final=True."""
    import tempfile
    import shutil
    tmp_results = tempfile.mkdtemp()
    tmp_preds = tempfile.mkdtemp()
    set_output_dirs(results_dir=tmp_results, predictions_dir=tmp_preds)
    try:
        _reset_registered_models()

        # Use a simple classical baseline for speed
        from sklearn.linear_model import LogisticRegression

        X_train = np.random.randn(100, 4)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(30, 4)
        y_val = np.random.randint(0, 2, 30)
        X_test = np.random.randn(20, 4)
        y_test = np.random.randint(0, 2, 20)

        def clf_factory(seed):
            return LogisticRegression(max_iter=200, random_state=seed)

        # With final=False (default), test metrics should be NaN/empty
        metrics = run_classical_baseline(
            model_name="test_logreg",
            model_type="classical",
            encoding="none",
            clf_factory=clf_factory,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            num_features=4,
            final=False,
        )
        assert len(metrics) == 3  # 3 seeds
        for m in metrics:
            assert m["test_acc"] == "" or np.isnan(m["test_acc"])
            assert m["test_f1"] == "" or np.isnan(m["test_f1"])
            assert m["test_roc_auc"] == "" or np.isnan(m["test_roc_auc"])

        # With final=True, test metrics should be populated
        _reset_registered_models()
        metrics_final = run_classical_baseline(
            model_name="test_logreg2",
            model_type="classical",
            encoding="none",
            clf_factory=clf_factory,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            num_features=4,
            final=True,
        )
        for m in metrics_final:
            assert isinstance(m["test_acc"], float)
            assert isinstance(m["test_f1"], float)
            assert isinstance(m["test_roc_auc"], float)
            assert 0 <= m["test_acc"] <= 1
            assert 0 <= m["test_roc_auc"] <= 1
    finally:
        shutil.rmtree(tmp_results)
        shutil.rmtree(tmp_preds)


def test_predictions_file_written():
    """Predictions .npy written per run when final=True."""
    import tempfile
    import shutil
    import os
    tmp_results = tempfile.mkdtemp()
    tmp_preds = tempfile.mkdtemp()
    set_output_dirs(results_dir=tmp_results, predictions_dir=tmp_preds)
    try:
        _reset_registered_models()

        from sklearn.linear_model import LogisticRegression

        X_train = np.random.randn(100, 4)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(30, 4)
        y_val = np.random.randint(0, 2, 30)
        X_test = np.random.randn(20, 4)
        y_test = np.random.randint(0, 2, 20)

        def clf_factory(seed):
            return LogisticRegression(max_iter=200, random_state=seed)

        metrics = run_classical_baseline(
            model_name="test_pred_write",
            model_type="classical",
            encoding="none",
            clf_factory=clf_factory,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            num_features=4,
            final=True,
        )

        for m in metrics:
            seed = m["seed"]
            pred_path = f"{tmp_preds}/test_pred_write_seed{seed}.npy"
            assert os.path.exists(pred_path), f"Missing {pred_path}"
            probs = np.load(pred_path)
            assert probs.shape == (20,)
            assert np.all(probs >= 0) and np.all(probs <= 1)
    finally:
        shutil.rmtree(tmp_results)
        shutil.rmtree(tmp_preds)


def test_classical_baseline_contract():
    """Classical baseline uses same CSV columns with qubits/depth/2q=0."""
    import tempfile
    import shutil
    tmp_results = tempfile.mkdtemp()
    tmp_preds = tempfile.mkdtemp()
    set_output_dirs(results_dir=tmp_results, predictions_dir=tmp_preds)
    try:
        _reset_registered_models()

        from sklearn.linear_model import LogisticRegression

        X_train = np.random.randn(100, 4)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(30, 4)
        y_val = np.random.randint(0, 2, 30)
        X_test = np.random.randn(20, 4)
        y_test = np.random.randint(0, 2, 20)

        def clf_factory(seed):
            return LogisticRegression(max_iter=200, random_state=seed)

        metrics = run_classical_baseline(
            model_name="test_contract",
            model_type="classical",
            encoding="none",
            clf_factory=clf_factory,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            num_features=4,
            final=False,
        )

        for m in metrics:
            assert m["qubits"] == 0
            assert m["circuit_depth"] == 0
            assert m["two_qubit_gates"] == 0
            assert m["model_type"] == "classical"
            assert m["encoding"] == "none"
            # All CSV columns present
            for col in CSV_COLUMNS:
                assert col in m
    finally:
        shutil.rmtree(tmp_results)
        shutil.rmtree(tmp_preds)


def test_csv_idempotent_rerun():
    """Re-running the same (model_name, seed) must not duplicate CSV rows."""
    import csv
    import tempfile
    import shutil
    tmp_results = tempfile.mkdtemp()
    tmp_preds = tempfile.mkdtemp()
    set_output_dirs(results_dir=tmp_results, predictions_dir=tmp_preds)
    try:
        from sklearn.linear_model import LogisticRegression

        X_train = np.random.randn(100, 4)
        y_train = np.random.randint(0, 2, 100)

        def clf_factory(seed):
            return LogisticRegression(max_iter=200, random_state=seed)

        # Run the SAME config twice (as a re-run would)
        for _ in range(2):
            _reset_registered_models()
            run_classical_baseline(
                model_name="idem_test",
                model_type="classical",
                encoding="none",
                clf_factory=clf_factory,
                X_train=X_train, y_train=y_train,
                X_val=X_train, y_val=y_train,
                X_test=X_train, y_test=y_train,
                num_features=4,
                final=True,
            )

        with open(f"{tmp_results}/metrics.csv", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["model_name"] == "idem_test"]
        # 3 seeds, no duplication after two full runs
        assert len(rows) == 3, f"expected 3 rows after re-run, got {len(rows)}"
        assert sorted(int(r["seed"]) for r in rows) == [42, 100, 2026]
    finally:
        shutil.rmtree(tmp_results)
        shutil.rmtree(tmp_preds)
