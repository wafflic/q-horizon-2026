"""
Phase 2-B models for Q//Horizon 2026 (task B).

Quantum: 6-qubit dense angle encoding VQC (L=2,3) reusing the shared VQCTrainer.
Classical: parameter-matched MLP (PyTorch), one hidden layer, same training
protocol as the VQC trainer, emitting the same CSV contract (qubits/depth/2q=0).

FIXED PROTOCOL (docs/contract.md):
- Seeds 42/100/2026; selection = mean VALIDATION macro-F1 across seeds.
- No test-row evaluation until final=True (trainer leakage guard).
- Quantum features: all 11, MinMaxScaler(0,pi) on TRAIN (X_*_amp from data_splits.npz).
- Classical features: StandardScaler on TRAIN (X_*_std) -- conventional MLP input;
  documented choice, the MLP is a separate classical baseline (parameter COUNT matched).

Encoding (per team plan):
  RY(x[0..5]) on qubits 0..5, RZ(x[6..10]) on qubits 0..4,
  then qml.StronglyEntanglingLayers(wires=range(6), n_layers=L).

Param counts: StronglyEntanglingLayers 18L + output scale/bias 2 = 18L+2
  dense_L2=38, dense_L3=56. MLP 13h+1: h=3 -> 40 (L2 match, +2), h=4 -> 53 (L3 match, -3).

CLI:
  python src/person2_models.py --phase smoke
  python src/person2_models.py --phase train
  python src/person2_models.py --phase final
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).parent))
import vqc_trainer as vt  # shared trainer: constants, CSV contract, helpers

N_QUBITS = 6
N_FEATURES = 11
MODELS_DIR = vt.RESULTS_DIR / "models"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data():
    d = np.load("data/processed/data_splits.npz", allow_pickle=True)
    return d


def _feat(x, i):
    """Feature i for a single sample (1D) or a batch (2D, broadcastable)."""
    return x[i] if x.ndim == 1 else x[:, i]


# --------------------------------------------------------------------------- #
# Quantum: dense angle VQC (reuses VQCTrainer)
# --------------------------------------------------------------------------- #
def make_dense_build(n_layers, captured):
    """Build a dense-angle circuit; capture the live weights dict for state saving."""

    def build_circuit(x, weights):
        captured["weights"] = weights  # same dict object mutated in place by trainer
        for q in range(6):
            qml.RY(_feat(x, q), wires=q)
        for k in range(5):
            qml.RZ(_feat(x, 6 + k), wires=k)
        qml.StronglyEntanglingLayers(weights=weights["weights"], wires=range(6))

    return build_circuit


def run_quantum_config(model_name, n_layers, d, seeds, final, max_epochs=None):
    """Train one dense config across seeds. Returns list of metric dicts."""
    Xtr, Xva, Xte = d["X_train_amp"], d["X_val_amp"], d["X_test_amp"]
    ytr, yva, yte = d["y_train"], d["y_val"], d["y_test"]
    weight_shapes = {"weights": (n_layers, N_QUBITS, 3)}
    captured = {}
    # One trainer per config (model_name uniqueness is enforced per process);
    # run_seed is called once per seed on the same trainer.
    trainer = vt.VQCTrainer(
        n_qubits=N_QUBITS,
        build_circuit=make_dense_build(n_layers, captured),
        model_name=model_name,
        model_type="quantum",
        encoding="dense_angle",
        num_features=N_FEATURES,
        layers=n_layers,
        weight_shapes=weight_shapes,
    )
    all_metrics = []
    for seed in seeds:
        m = trainer.run_seed(
            seed=seed,
            X_train=Xtr, y_train=ytr,
            X_val=Xva, y_val=yva,
            X_test=Xte, y_test=yte,
            final=final,
            max_epochs=max_epochs,
        )
        _save_quantum_state(model_name, seed, n_layers, trainer, captured)
        all_metrics.append(m)
    return all_metrics


def _save_quantum_state(model_name, seed, n_layers, trainer, captured):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    weights = captured.get("weights", {})
    state = {
        "model_name": model_name,
        "seed": seed,
        "n_layers": n_layers,
        "n_qubits": N_QUBITS,
        "weights": {k: v.detach().cpu() for k, v in weights.items()},
        "output_scale": trainer.output_scale.detach().cpu(),
        "output_bias": trainer.output_bias.detach().cpu(),
    }
    torch.save(state, MODELS_DIR / f"{model_name}_seed{seed}.pt")


def circuit_metrics_report(n_layers):
    """Decomposed circuit metrics (depth, 2q gates, inventory, decomposed_ok)."""
    from circuit_metrics import decompose_and_count

    dev = qml.device(vt.DEVICE, wires=N_QUBITS)

    def build_circuit(x, weights):
        for q in range(6):
            qml.RY(x[q], wires=q)
        for k in range(5):
            qml.RZ(x[6 + k], wires=k)
        qml.StronglyEntanglingLayers(weights=weights["weights"], wires=range(6))

    @qml.qnode(dev, interface="torch", diff_method=vt.DIFF_METHOD)
    def qnode(x, weights):
        build_circuit(x, weights)
        return qml.expval(qml.PauliZ(0))

    x = torch.rand(N_FEATURES, dtype=torch.float64)
    w = {"weights": 0.01 * torch.randn(n_layers, N_QUBITS, 3, dtype=torch.float64)}
    return decompose_and_count(qnode, (x, w))


# --------------------------------------------------------------------------- #
# Classical: parameter-matched MLP (own torch loop, same protocol)
# --------------------------------------------------------------------------- #
class MatchedMLP(nn.Module):
    """11 -> h -> 1. Trainable params = 13h + 1."""

    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEATURES, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _count_mlp_params(h):
    return sum(p.numel() for p in MatchedMLP(h).parameters())


def _append_classical_csv(metrics):
    """Idempotent CSV write using shared trainer's dedup logic."""
    vt.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    existing_rows = []
    if vt.METRICS_CSV.exists():
        with open(vt.METRICS_CSV, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not (row.get("model_name") == metrics["model_name"] and row.get("seed") == str(metrics["seed"])):
                    existing_rows.append(row)

    new_row = {k: metrics.get(k, "") for k in vt.CSV_COLUMNS}

    with open(vt.METRICS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=vt.CSV_COLUMNS)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow(row)
        writer.writerow(new_row)


def _save_mlp_state(model_name, seed, h, model):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_name": model_name, "seed": seed, "h": h, "state_dict": model.state_dict()},
        MODELS_DIR / f"{model_name}_seed{seed}.pt",
    )


def _run_mlp_seed(model_name, h, seed, d, final, max_epochs=None):
    """Train one MLP seed mirroring VQCTrainer.run_seed protocol."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr = torch.tensor(d["X_train_std"], dtype=torch.float64)
    ytr = torch.tensor(d["y_train"], dtype=torch.float64)
    Xva = torch.tensor(d["X_val_std"], dtype=torch.float64)
    yva = d["y_val"]
    Xte = torch.tensor(d["X_test_std"], dtype=torch.float64)
    yte = d["y_test"]

    model = MatchedMLP(h).double()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 13 * h + 1, f"param count {n_params} != 13h+1={13*h+1}"

    pos_weight = (ytr == 0).sum().float() / (ytr == 1).sum().float()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=vt.LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=vt.LR_SCHEDULE_FACTOR,
        patience=vt.LR_SCHEDULE_PATIENCE, min_lr=vt.MIN_LR,
    )

    best_val_f1 = -1.0
    patience_counter = 0
    best_state = None
    t0 = time.perf_counter()
    eff_epochs = max_epochs if max_epochs is not None else vt.MAX_EPOCHS
    for _ in range(eff_epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), vt.BATCH_SIZE):
            idx = perm[i:i + vt.BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(Xva)).numpy()
            val_f1 = f1_score(yva, (val_probs >= vt.DECISION_THRESHOLD).astype(int), average="macro")
        scheduler.step(val_f1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            best_state = {k: v.clone().detach() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= vt.EARLY_STOP_PATIENCE:
                break
    train_time = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        val_probs = torch.sigmoid(model(Xva)).numpy()
        val_f1 = f1_score(yva, (val_probs >= vt.DECISION_THRESHOLD).astype(int), average="macro")

    test_acc = test_f1 = test_roc_auc = np.nan
    if final:
        with torch.no_grad():
            test_probs = torch.sigmoid(model(Xte)).numpy()
            test_preds = (test_probs >= vt.DECISION_THRESHOLD).astype(int)
            test_acc = accuracy_score(yte, test_preds)
            test_f1 = f1_score(yte, test_preds, average="macro")
            test_roc_auc = vt._roc_auc_score(yte, test_probs)
        vt.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        np.save(vt.PREDICTIONS_DIR / f"{model_name}_seed{seed}.npy", test_probs)

    _save_mlp_state(model_name, seed, h, model)
    return {
        "model_name": model_name,
        "model_type": "classical",
        "encoding": "mlp_matched",
        "qubits": 0,
        "num_features": N_FEATURES,
        "layers": 0,
        "trainable_params": n_params,
        "circuit_depth": 0,
        "two_qubit_gates": 0,
        "train_time_sec": round(train_time, 3),
        "seed": seed,
        "val_f1": round(val_f1, 6),
        "test_acc": round(test_acc, 6) if not np.isnan(test_acc) else "",
        "test_f1": round(test_f1, 6) if not np.isnan(test_f1) else "",
        "test_roc_auc": round(test_roc_auc, 6) if not np.isnan(test_roc_auc) else "",
    }


def run_mlp_config(model_name, h, d, seeds, final, max_epochs=None):
    vt._register_model_name(model_name)
    out = []
    for seed in seeds:
        m = _run_mlp_seed(model_name, h, seed, d, final, max_epochs)
        _append_classical_csv(m)
        out.append(m)
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
QUANTUM_CONFIGS = {"dense_L2": 2, "dense_L3": 3}
MLP_CONFIGS = {"mlp_matched_L2": 3, "mlp_matched_L3": 4}


def _print_metrics_table(all_metrics):
    print(f"\n{'model_name':<16}{'seed':<6}{'val_f1':<10}{'test_acc':<10}{'test_f1':<10}{'test_roc_auc'}")
    for m in all_metrics:
        print(f"{m['model_name']:<16}{m['seed']:<6}{str(m['val_f1']):<10}"
              f"{str(m['test_acc']):<10}{str(m['test_f1']):<10}{m['test_roc_auc']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "train", "final"], required=True)
    ap.add_argument("--models", nargs="*", default=None,
                    help="subset of model names (default: all)")
    args = ap.parse_args()

    final = args.phase == "final"
    seeds = [42] if args.phase == "smoke" else vt.SEEDS
    max_epochs = 3 if args.phase == "smoke" else None

    if args.phase == "smoke":
        # Isolated output dir; small subset; NO test rows.
        smoke_dir = Path("results/smoke_p2")
        vt.set_output_dirs(results_dir=smoke_dir, predictions_dir=smoke_dir / "predictions")
        globals()["MODELS_DIR"] = smoke_dir / "models"

    d = load_data()
    if args.phase == "smoke":
        def _sub(k, v):
            if k.startswith("X_train") or k == "y_train":
                return v[:200]
            if k.startswith("X_val") or k == "y_val":
                return v[:50]
            return v
        d = {k: _sub(k, v) for k, v in d.items()}

    want = set(args.models) if args.models else set(QUANTUM_CONFIGS) | set(MLP_CONFIGS)
    collected = []

    print(f"=== Phase {args.phase} | seeds={seeds} | final={final} ===")
    for name, L in QUANTUM_CONFIGS.items():
        if name in want:
            print(f"\n-- quantum {name} (L={L}) --")
            collected += run_quantum_config(name, L, d, seeds, final, max_epochs)
            cm = circuit_metrics_report(L)
            print(f"   circuit: depth={cm.depth} 2q={cm.two_qubit_gates} "
                  f"inv={cm.gate_inventory} decomposed_ok={cm.decomposed_ok}")
    for name, h in MLP_CONFIGS.items():
        if name in want:
            print(f"\n-- classical {name} (h={h}, params={_count_mlp_params(h)}) --")
            collected += run_mlp_config(name, h, d, seeds, final, max_epochs)

    _print_metrics_table(collected)
    print(f"\nDone. {len(collected)} runs.")


if __name__ == "__main__":
    main()
