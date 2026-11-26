"""
Person 1 (Task A) models for Q//Horizon 2026 Phase 2-A.

Quantum: 8-qubit angle-encoding VQC (AngleEmbedding Y + StronglyEntanglingLayers),
         L in {2, 3}. Features = MI top-8, MinMax(0, pi) scaling (pre-fit on train).
Classical: Random Forest baseline (all 11 features, StandardScaler, pre-fit on train).

Reuses the FROZEN shared trainer (src/vqc_trainer.py) and circuit_metrics. This file
only adds: the angle circuit builder, a thin StateSavingVQCTrainer subclass (the shared
trainer does not expose trained weights, so we capture them to results/models/ for
Phase 4 reload), and a small RF tuning helper. No shared file is modified.
"""
import sys
from pathlib import Path

import pennylane as qml
import torch

# src/ on path so the trainer's bare `from circuit_metrics import ...` resolves.
sys.path.insert(0, str(Path(__file__).parent))

from vqc_trainer import VQCTrainer  # noqa: E402

MODELS_DIR = Path("results/models")


def make_angle_build(n_qubits: int):
    """Return a build_circuit(x, weights) for n-qubit angle encoding + SEL."""

    def build_circuit(x, weights):
        qml.AngleEmbedding(features=x, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights=weights["weights"], wires=range(n_qubits))

    return build_circuit


class StateSavingVQCTrainer(VQCTrainer):
    """VQCTrainer that captures the best trained weights and saves them to .pt.

    run_seed is a faithful copy of the frozen trainer's method (it does not return or
    store the circuit weights); the only additions are capturing the restored best
    weights and, when final=True, saving them so Phase 4 can reload the model.
    shortcut: duplicated trainer loop, upgrade if the frozen trainer starts exposing weights.
    """

    def run_seed(self, seed, X_train, y_train, X_val, y_val, X_test, y_test,
                 final=False, max_epochs=None):
        import time
        import numpy as np
        import torch.nn as nn
        from sklearn.metrics import f1_score, accuracy_score
        from vqc_trainer import (
            LR, BATCH_SIZE, MAX_EPOCHS, EARLY_STOP_PATIENCE, LR_SCHEDULE_FACTOR,
            LR_SCHEDULE_PATIENCE, MIN_LR, DECISION_THRESHOLD, PREDICTIONS_DIR,
            _roc_auc_score,
        )

        torch.manual_seed(seed)
        np.random.seed(seed)

        weights = {}
        for name, shape in self.weight_shapes.items():
            weights[name] = nn.Parameter(0.01 * torch.randn(*shape, dtype=torch.float64))

        Xtr = torch.tensor(X_train, dtype=torch.float64)
        ytr = torch.tensor(y_train, dtype=torch.float64)
        Xva = torch.tensor(X_val, dtype=torch.float64)
        Xte = torch.tensor(X_test, dtype=torch.float64)

        all_params = list(weights.values()) + [self.output_scale, self.output_bias]
        opt = torch.optim.Adam(all_params, lr=LR)
        loss_fn = self._make_loss_fn(ytr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=LR_SCHEDULE_FACTOR, patience=LR_SCHEDULE_PATIENCE, min_lr=MIN_LR
        )

        if self._circuit_depth is None:
            self._circuit_depth, self._two_qubit_gates = self._get_circuit_metrics(Xtr[0], weights)
            self._trainable_params = self._count_params(weights)

        best_val_f1 = -1.0
        patience_counter = 0
        best_weights = best_scale = best_bias = None
        t0 = time.perf_counter()

        effective_max_epochs = max_epochs if max_epochs is not None else MAX_EPOCHS
        for epoch in range(effective_max_epochs):
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(Xtr), BATCH_SIZE):
                idx = perm[i: i + BATCH_SIZE]
                opt.zero_grad()
                logits = self.output_scale * self.qnode(Xtr[idx], weights) + self.output_bias
                loss = loss_fn(logits, ytr[idx])
                loss.backward()
                opt.step()

            with torch.no_grad():
                val_probs = torch.sigmoid(self.output_scale * self.qnode(Xva, weights) + self.output_bias).numpy()
                val_f1 = f1_score(y_val, (val_probs >= DECISION_THRESHOLD).astype(int), average="macro")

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

        if best_weights is not None:
            for k in weights:
                weights[k].data = best_weights[k]
            self.output_scale.data = best_scale
            self.output_bias.data = best_bias

        with torch.no_grad():
            val_probs = torch.sigmoid(self.output_scale * self.qnode(Xva, weights) + self.output_bias).numpy()
            val_f1 = f1_score(y_val, (val_probs >= DECISION_THRESHOLD).astype(int), average="macro")

        test_acc = test_f1 = test_roc_auc = float("nan")
        if final:
            with torch.no_grad():
                test_probs = torch.sigmoid(self.output_scale * self.qnode(Xte, weights) + self.output_bias).numpy()
                test_preds = (test_probs >= DECISION_THRESHOLD).astype(int)
                test_acc = accuracy_score(y_test, test_preds)
                test_f1 = f1_score(y_test, test_preds, average="macro")
                test_roc_auc = _roc_auc_score(y_test, test_probs)
                PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
                np.save(PREDICTIONS_DIR / f"{self.model_name}_seed{seed}.npy", test_probs)

            # Save trained state for Phase 4 reload / coordinator verification.
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            state = {
                "model_name": self.model_name,
                "seed": seed,
                "n_qubits": self.n_qubits,
                "layers": self.layers,
                "weights": {k: v.detach().cpu() for k, v in weights.items()},
                "output_scale": float(self.output_scale.detach()),
                "output_bias": float(self.output_bias.detach()),
                "val_f1": round(float(val_f1), 6),
            }
            torch.save(state, MODELS_DIR / f"{self.model_name}_seed{seed}.pt")

        def _r(x):
            return round(float(x), 6) if not (isinstance(x, float) and np.isnan(x)) else ""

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
            "val_f1": round(float(val_f1), 6),
            "test_acc": _r(test_acc),
            "test_f1": _r(test_f1),
            "test_roc_auc": _r(test_roc_auc),
        }
        self._append_csv(metrics)
        return metrics
