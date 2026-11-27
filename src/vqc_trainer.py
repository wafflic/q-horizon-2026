"""
Shared VQC trainer for Q//Horizon 2026.
Every model worker imports and reuses this; NOT a script.

Contract (see docs/contract.md):
- PennyLane default.qubit + PyTorch backprop (diff_method="backprop")
- Adam, BCEWithLogitsLoss with pos_weight = n_neg/n_pos (train)
- Logit readout with trainable output_scale and output_bias
- Decision threshold fixed 0.5
- Batch size 32, max epochs 60, early stopping on mean val macro-F1 (patience=8)
- LR 0.01, halve on plateau (patience=4, min_lr=1e-4)
- Seeds [42, 100, 2026]; wall-time per run
- LEAKAGE GUARD: test evaluation ONLY when caller passes final=True
- model_name MUST be unique per config (angle_L2, dense_L3, amp_L2, reup_R2, ...)
- trainable_params counts ALL trainable tensors including output scale/bias
- ROC-AUC on positive-class (stable=1) scores via _roc_auc_score helper
- Classical baseline runner with same CSV/prediction contract
"""
import csv
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Contract constants
SEEDS = [42, 100, 2026]
BATCH_SIZE = 32
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 8
LR = 0.01
LR_SCHEDULE_PATIENCE = 4
LR_SCHEDULE_FACTOR = 0.5
MIN_LR = 1e-4
DEVICE = "default.qubit"
DIFF_METHOD = "backprop"
DECISION_THRESHOLD = 0.5

# CSV columns (exact order per contract)
CSV_COLUMNS = [
    "model_name",
    "model_type",
    "encoding",
    "qubits",
    "num_features",
    "layers",
    "trainable_params",
    "circuit_depth",
    "two_qubit_gates",
    "train_time_sec",
    "seed",
    "val_f1",
    "test_acc",
    "test_f1",
    "test_roc_auc",
]

RESULTS_DIR = Path("results")
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_CSV = RESULTS_DIR / "metrics.csv"

_REGISTERED_MODELS = set()


def _reset_registered_models() -> None:
    """For tests only."""
    _REGISTERED_MODELS.clear()


def set_output_dirs(results_dir: Path = None, predictions_dir: Path = None) -> None:
    """Override output directories (for smoke tests / isolation)."""
    global RESULTS_DIR, PREDICTIONS_DIR, METRICS_CSV
    if results_dir is not None:
        RESULTS_DIR = Path(results_dir)
    if predictions_dir is not None:
        PREDICTIONS_DIR = Path(predictions_dir)
    METRICS_CSV = RESULTS_DIR / "metrics.csv"


def _register_model_name(name: str) -> None:
    """Enforce unique model_name per configuration."""
    if name in _REGISTERED_MODELS:
        raise ValueError(f"Duplicate model_name: {name}. Must be unique per configuration.")
    _REGISTERED_MODELS.add(name)


def _roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    ROC-AUC on positive class (stable=1).
    y_score: model's predicted PROBABILITY for class 1 (stable), in [0, 1].
    Callers pass sigmoid/softmax outputs; logits must be squashed first.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    if y_score.min() < 0.0 or y_score.max() > 1.0:
        raise ValueError("y_score must be probabilities in [0, 1]; squash logits first")
    return roc_auc_score(y_true, y_score)


def _feat(x, i):
    """Feature i for a single sample (1D) or a batch (2D, broadcastable)."""
    return x[i] if x.ndim == 1 else x[:, i]


class VQCTrainer:
    """
    Shared trainer for variational quantum classifiers.

    Usage:
        trainer = VQCTrainer(n_qubits, build_circuit_fn, model_name, ...)
        for seed in SEEDS:
            trainer.run_seed(seed, X_train, y_train, X_val, y_val, X_test, y_test, final=False)
        # After all seeds and configs frozen:
        trainer.run_seed(seed, ..., final=True)  # only then test is evaluated
    """

    def __init__(
        self,
        n_qubits: int,
        build_circuit: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        model_name: str,
        model_type: str,
        encoding: str,
        num_features: int,
        layers: int,
        weight_shapes: dict,
    ):
        """
        Args:
            n_qubits: number of qubits (<=10)
            build_circuit: function(x, weights) -> expval(PauliZ(0))
                x: (n_features,) tensor, weights: dict of parameter tensors
            model_name: unique identifier, e.g. "angle_L2", "dense_L3", "amp_L2", "reup_R2"
            model_type: "quantum" or "classical"
            encoding: "angle", "dense_angle", "amplitude", "reuploading", etc.
            num_features: number of input features used
            layers: number of ansatz layers (L) or reuploading blocks (R)
            weight_shapes: dict of weight tensor shapes for qml.StronglyEntanglingLayers etc.
        """
        if n_qubits > 10:
            raise ValueError(f"n_qubits={n_qubits} exceeds 10-qubit limit")
        _register_model_name(model_name)

        self.n_qubits = n_qubits
        self.build_circuit = build_circuit
        self.model_name = model_name
        self.model_type = model_type
        self.encoding = encoding
        self.num_features = num_features
        self.layers = layers
        self.weight_shapes = weight_shapes

        # PennyLane device + qnode
        self.dev = qml.device(DEVICE, wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method=DIFF_METHOD)
        def qnode(x, weights):
            build_circuit(x, weights)
            return qml.expval(qml.PauliZ(0))

        self.qnode = qnode

        # Output layer: logit = output_scale * expval + output_bias
        self.output_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.output_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        # Circuit specs for metrics (depth, 2q gates)
        self._circuit_depth = None
        self._two_qubit_gates = None
        self._trainable_params = None

    def _count_params(self, weights: dict) -> int:
        total = 0
        for w in weights.values():
            total += w.numel()
        # Include output scale and bias
        total += 2
        return total

    def _get_circuit_metrics(self, sample_x: torch.Tensor, sample_w: dict) -> tuple[int, int]:
        """Extract DECOMPOSED circuit depth and 2-qubit gate count via circuit_metrics authority."""
        from circuit_metrics import decompose_and_count

        metrics = decompose_and_count(self.qnode, (sample_x, sample_w))
        if not metrics.decomposed_ok:
            raise RuntimeError(f"Circuit {self.model_name} failed decomposition: {metrics.gate_inventory}")
        return int(metrics.depth), int(metrics.two_qubit_gates)

    def _make_loss_fn(self, y_train: torch.Tensor) -> nn.Module:
        pos_weight = (y_train == 0).sum().float() / (y_train == 1).sum().float()
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def run_seed(
        self,
        seed: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        final: bool = False,
        max_epochs: int = None,
    ) -> dict:
        """
        Run training for one seed. Returns metrics dict.
        If final=False (default), test set is NOT evaluated (leakage guard).
        max_epochs: override default MAX_EPOCHS (for smoke tests).
        """
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Init weights
        weights = {}
        for name, shape in self.weight_shapes.items():
            weights[name] = nn.Parameter(0.01 * torch.randn(*shape, dtype=torch.float64))

        # Tensors
        Xtr = torch.tensor(X_train, dtype=torch.float64)
        ytr = torch.tensor(y_train, dtype=torch.float64)
        Xva = torch.tensor(X_val, dtype=torch.float64)
        yva = torch.tensor(y_val, dtype=torch.float64)
        Xte = torch.tensor(X_test, dtype=torch.float64)
        yte = torch.tensor(y_test, dtype=torch.float64)

        # Optimizer & loss
        all_params = list(weights.values()) + [self.output_scale, self.output_bias]
        opt = torch.optim.Adam(all_params, lr=LR)
        loss_fn = self._make_loss_fn(ytr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=LR_SCHEDULE_FACTOR, patience=LR_SCHEDULE_PATIENCE, min_lr=MIN_LR
        )

        # Circuit metrics (once)
        if self._circuit_depth is None:
            sample_x = Xtr[0]
            self._circuit_depth, self._two_qubit_gates = self._get_circuit_metrics(sample_x, weights)
            self._trainable_params = self._count_params(weights)

        # Training loop
        best_val_f1 = -1.0
        patience_counter = 0
        best_weights = None
        best_scale = None
        best_bias = None
        t0 = time.perf_counter()

        effective_max_epochs = max_epochs if max_epochs is not None else MAX_EPOCHS
        for epoch in range(effective_max_epochs):
            # Shuffle
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(Xtr), BATCH_SIZE):
                idx = perm[i : i + BATCH_SIZE]
                xb = Xtr[idx]
                yb = ytr[idx]

                opt.zero_grad()
                # Batched execution: single qnode call for the whole batch
                logits = self.output_scale * self.qnode(xb, weights) + self.output_bias
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()

            # Validation
            with torch.no_grad():
                val_logits = self.output_scale * self.qnode(Xva, weights) + self.output_bias
                val_probs = torch.sigmoid(val_logits).numpy()
                val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)
                val_f1 = f1_score(y_val, val_preds, average="macro")

            scheduler.step(val_f1)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                best_weights = {k: v.clone().detach() for k, v in weights.items()}
                best_scale = self.output_scale.clone().detach()
                best_bias = self.output_bias.clone().detach()
            else:
                patience_counter += 1
                if patience_counter >= EARLY_STOP_PATIENCE:
                    break

        train_time = time.perf_counter() - t0

        # Restore best
        if best_weights is not None:
            for k in weights:
                weights[k].data = best_weights[k]
            self.output_scale.data = best_scale
            self.output_bias.data = best_bias

        # Validation metrics (final best)
        with torch.no_grad():
            val_logits = self.output_scale * self.qnode(Xva, weights) + self.output_bias
            val_probs = torch.sigmoid(val_logits).numpy()
            val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)
            val_f1 = f1_score(y_val, val_preds, average="macro")

        # Test evaluation ONLY if final=True
        test_acc = test_f1 = test_roc_auc = np.nan
        test_probs = None
        if final:
            with torch.no_grad():
                test_logits = self.output_scale * self.qnode(Xte, weights) + self.output_bias
                test_probs = torch.sigmoid(test_logits).numpy()
                test_preds = (test_probs >= DECISION_THRESHOLD).astype(int)
                test_acc = accuracy_score(y_test, test_preds)
                test_f1 = f1_score(y_test, test_preds, average="macro")
                test_roc_auc = _roc_auc_score(y_test, test_probs)

                # Save predictions
                PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
                pred_path = PREDICTIONS_DIR / f"{self.model_name}_seed{seed}.npy"
                np.save(pred_path, test_probs)

        metrics = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "encoding": self.encoding,
            "qubits": self.n_qubits,
            "num_features": self.num_features,
            "layers": self.layers,
            "trainable_params": self._trainable_params,
            "circuit_depth": self._circuit_depth,
            "two_qubit_gates": self._two_qubit_gates,
            "train_time_sec": round(train_time, 3),
            "seed": seed,
            "val_f1": round(val_f1, 6),
            "test_acc": round(test_acc, 6) if not np.isnan(test_acc) else "",
            "test_f1": round(test_f1, 6) if not np.isnan(test_f1) else "",
            "test_roc_auc": round(test_roc_auc, 6) if not np.isnan(test_roc_auc) else "",
        }
        self._append_csv(metrics)
        return metrics

    def _append_csv(self, metrics: dict) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        # Read existing rows, drop any with same (model_name, seed), then rewrite
        existing_rows = []
        if METRICS_CSV.exists():
            with open(METRICS_CSV, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Keep rows that DON'T match this model_name AND seed
                    if not (row.get("model_name") == metrics["model_name"] and row.get("seed") == str(metrics["seed"])):
                        existing_rows.append(row)

        # Ensure empty strings for NaN test metrics
        new_row = {k: metrics.get(k, "") for k in CSV_COLUMNS}

        # Write all existing + new row
        with open(METRICS_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in existing_rows:
                writer.writerow(row)
            writer.writerow(new_row)


def run_classical_baseline(
    model_name: str,
    model_type: str,
    encoding: str,
    clf_factory: Callable,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_features: int,
    final: bool = False,
) -> list[dict]:
    """
    Run classical baseline across all 3 seeds with same CSV/prediction contract.
    qubits, circuit_depth, two_qubit_gates = 0 for classical.
    """
    _register_model_name(model_name)
    all_metrics = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)

        clf = clf_factory(seed)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        # Validation
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= DECISION_THRESHOLD).astype(int)
        val_f1 = f1_score(y_val, val_preds, average="macro")

        test_acc = test_f1 = test_roc_auc = np.nan
        test_probs = None
        if final:
            test_probs = clf.predict_proba(X_test)[:, 1]
            test_preds = (test_probs >= DECISION_THRESHOLD).astype(int)
            test_acc = accuracy_score(y_test, test_preds)
            test_f1 = f1_score(y_test, test_preds, average="macro")
            test_roc_auc = _roc_auc_score(y_test, test_probs)

            PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
            pred_path = PREDICTIONS_DIR / f"{model_name}_seed{seed}.npy"
            np.save(pred_path, test_probs)

        metrics = {
            "model_name": model_name,
            "model_type": model_type,
            "encoding": encoding,
            "qubits": 0,
            "num_features": num_features,
            "layers": 0,
            "trainable_params": 0,  # Not applicable for classical in same way
            "circuit_depth": 0,
            "two_qubit_gates": 0,
            "train_time_sec": round(train_time, 3),
            "seed": seed,
            "val_f1": round(val_f1, 6),
            "test_acc": round(test_acc, 6) if not np.isnan(test_acc) else "",
            "test_f1": round(test_f1, 6) if not np.isnan(test_f1) else "",
            "test_roc_auc": round(test_roc_auc, 6) if not np.isnan(test_roc_auc) else "",
        }
        # Idempotent CSV write: read, dedup, rewrite (same logic as VQCTrainer._append_csv)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        existing_rows = []
        if METRICS_CSV.exists():
            with open(METRICS_CSV, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if not (row.get("model_name") == metrics["model_name"] and row.get("seed") == str(metrics["seed"])):
                        existing_rows.append(row)

        new_row = {k: metrics.get(k, "") for k in CSV_COLUMNS}

        with open(METRICS_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in existing_rows:
                writer.writerow(row)
            writer.writerow(new_row)

        all_metrics.append(metrics)
    return all_metrics
