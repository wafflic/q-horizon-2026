"""
Phase 2-D models for Q//Horizon 2026 — Person 4.

QUANTUM — 4-qubit data re-uploading VQC:
  - All 11 features, MinMaxScaler(0, pi) values (X_*_amp in data/processed/data_splits.npz,
    produced by the frozen scaler in scalers.pkl — not refit here).
  - Per block: 12 rotation slots on 4 qubits (RY feats 0-3 on q0-q3, RZ feats 4-7 on q0-q3,
    RX feats 8-10 on q0-q2; slot 12 is zero-padded and omitted — identity RX(0)), then one
    trainable StronglyEntanglingLayers layer (Rot + CNOT ring). Repeated R times.
  - Trained via the shared VQCTrainer (src/vqc_trainer.py) with its fixed contract
    defaults (Adam lr 0.01, halve-on-plateau, BCEWithLogitsLoss pos_weight, threshold 0.5,
    batch 32, max 60 epochs, early stop mean val macro-F1 patience 8).

CLASSICAL — Logistic Regression (sklearn):
  - All 11 features, StandardScaler values (X_*_std).
  - C tuned in {0.01, 0.1, 1, 10, 100} strictly on validation, selected by mean val
    macro-F1 across seeds [42, 100, 2026].

Outputs (results/ is gitignored):
  results/metrics.csv                               (appended by shared trainer)
  results/predictions/{model_name}_seed{seed}.npy   (final=True only)
  results/models/reup_R{R}_seed{seed}.pt            (quantum states, weights+output scale/bias)
  results/models/logreg_seed{seed}.pkl              (fitted sklearn models)
  results/person4_circuit_metrics.json
  results/person4_logreg_choice.json
  results/person4_val_report.json / .md

Phase scripts live in scripts/run_person4.py (smoke / circuit-metrics / val / test).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))

from vqc_trainer import (  # noqa: E402
    DECISION_THRESHOLD,
    SEEDS,
    VQCTrainer,
    _reset_registered_models,
    run_classical_baseline,
    set_output_dirs,
)

N_QUBITS = 4
N_FEATURES = 11
R_VALUES = [2, 3, 4]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
RESULTS = Path("results")
MODELS_DIR = RESULTS / "models"

# Captured by build_reup_circuit on every forward call; the trainer mutates these
# Parameter tensors in place (init, then best-weight restore), so this reference holds
# the final best weights after run_seed returns.
_LAST_QUANTUM_WEIGHTS: dict = {}
# Fitted sklearn models captured by the clf_factory passed to run_classical_baseline.
_LAST_CLFS: list = []


def load_data() -> dict:
    d = np.load("data/processed/data_splits.npz", allow_pickle=True)
    return {
        "X_train_amp": d["X_train_amp"],
        "X_val_amp": d["X_val_amp"],
        "X_test_amp": d["X_test_amp"],
        "X_train_std": d["X_train_std"],
        "X_val_std": d["X_val_std"],
        "X_test_std": d["X_test_std"],
        "y_train": d["y_train"],
        "y_val": d["y_val"],
        "y_test": d["y_test"],
    }


def _feat(x, j):
    """Feature j for 1-D sample or batched input."""
    return x[:, j] if x.ndim > 1 else x[j]


def build_reup_circuit(x, weights):
    """R data-re-uploading blocks; weights['weights'] has shape (R, 4, 3)."""
    w = weights["weights"]
    r_blocks = w.shape[0]
    _LAST_QUANTUM_WEIGHTS["weights"] = weights  # capture for state saving
    for r in range(r_blocks):
        qml.RY(_feat(x, 0), wires=0)
        qml.RY(_feat(x, 1), wires=1)
        qml.RY(_feat(x, 2), wires=2)
        qml.RY(_feat(x, 3), wires=3)
        qml.RZ(_feat(x, 4), wires=0)
        qml.RZ(_feat(x, 5), wires=1)
        qml.RZ(_feat(x, 6), wires=2)
        qml.RZ(_feat(x, 7), wires=3)
        qml.RX(_feat(x, 8), wires=0)
        qml.RX(_feat(x, 9), wires=1)
        qml.RX(_feat(x, 10), wires=2)
        # slot 12 (RX on q3) is zero-padded: RX(0) is the identity, so it is omitted.
        qml.StronglyEntanglingLayers(w[r : r + 1], wires=range(N_QUBITS))


def make_reup_trainer(r: int, model_name: str = None) -> VQCTrainer:
    return VQCTrainer(
        n_qubits=N_QUBITS,
        build_circuit=build_reup_circuit,
        model_name=model_name or f"reup_R{r}",
        model_type="quantum",
        encoding="reuploading",
        num_features=N_FEATURES,
        layers=r,
        weight_shapes={"weights": (r, N_QUBITS, 3)},
    )


def save_quantum_state(trainer: VQCTrainer, seed: int, models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{trainer.model_name}_seed{seed}.pt"
    torch.save(
        {
            "model_name": trainer.model_name,
            "seed": seed,
            "weight_shapes": trainer.weight_shapes,
            "weights": {k: v.detach().cpu().clone() for k, v in _LAST_QUANTUM_WEIGHTS["weights"].items()},
            "output_scale": trainer.output_scale.detach().cpu().clone(),
            "output_bias": trainer.output_bias.detach().cpu().clone(),
        },
        path,
    )


def run_reup(r, data, final, seeds=None, max_epochs=None, model_name=None, models_dir=MODELS_DIR):
    """Train reup_R{r} across seeds with the shared trainer. final=True adds ONE test pass."""
    trainer = make_reup_trainer(r, model_name=model_name)
    rows = []
    for seed in seeds or SEEDS:
        m = trainer.run_seed(
            seed=seed,
            X_train=data["X_train_amp"],
            y_train=data["y_train"],
            X_val=data["X_val_amp"],
            y_val=data["y_val"],
            X_test=data["X_test_amp"],
            y_test=data["y_test"],
            final=final,
            max_epochs=max_epochs,
        )
        rows.append(m)
        if models_dir is not None:
            save_quantum_state(trainer, seed, models_dir)
        print(
            f"[{trainer.model_name}] seed={seed} final={final} val_f1={m['val_f1']} "
            f"test_f1={m['test_f1']!r} depth={m['circuit_depth']} "
            f"2q={m['two_qubit_gates']} time={m['train_time_sec']}s",
            flush=True,
        )
    return rows


def tune_logreg(data) -> tuple:
    """Grid search C on validation ONLY. Returns (best_C, records)."""
    records = []
    for c in C_GRID:
        f1s = []
        for seed in SEEDS:
            np.random.seed(seed)
            torch.manual_seed(seed)
            clf = LogisticRegression(C=c, max_iter=1000, random_state=seed)
            clf.fit(data["X_train_std"], data["y_train"])
            val_probs = clf.predict_proba(data["X_val_std"])[:, 1]
            f1s.append(float(f1_score(data["y_val"], (val_probs >= DECISION_THRESHOLD).astype(int), average="macro")))
        rec = {"C": c, "val_f1_per_seed": f1s, "mean_val_f1": float(np.mean(f1s))}
        records.append(rec)
        print(f"[logreg-tune] C={c} mean_val_f1={rec['mean_val_f1']:.6f} per_seed={[round(f, 6) for f in f1s]}", flush=True)
    best = max(records, key=lambda r: r["mean_val_f1"])
    return best["C"], records


def run_logreg(c, data, final, models_dir=MODELS_DIR):
    """Frozen logreg config via the shared classical runner (same CSV/prediction contract)."""
    _LAST_CLFS.clear()

    def clf_factory(seed):
        clf = LogisticRegression(C=c, max_iter=1000, random_state=seed)
        _LAST_CLFS.append(clf)
        return clf

    rows = run_classical_baseline(
        model_name="logreg",
        model_type="classical",
        encoding="none",
        clf_factory=clf_factory,
        X_train=data["X_train_std"],
        y_train=data["y_train"],
        X_val=data["X_val_std"],
        y_val=data["y_val"],
        X_test=data["X_test_std"],
        y_test=data["y_test"],
        num_features=N_FEATURES,
        final=final,
    )
    models_dir.mkdir(parents=True, exist_ok=True)
    for m, clf in zip(rows, _LAST_CLFS):
        with open(models_dir / f"logreg_seed{m['seed']}.pkl", "wb") as f:
            pickle.dump({"model_name": "logreg", "C": c, "seed": m["seed"], "clf": clf}, f)
    for m in rows:
        print(f"[logreg] C={c} seed={m['seed']} final={final} val_f1={m['val_f1']} test_f1={m['test_f1']!r}", flush=True)
    return rows


def circuit_metrics_phase() -> dict:
    """Decompose EVERY config to {RX, RY, RZ, CNOT} and count depth / 2q gates."""
    from circuit_metrics import decompose_and_count

    data = load_data()
    torch.manual_seed(42)
    np.random.seed(42)
    report = {}
    for r in R_VALUES:
        trainer = make_reup_trainer(r)
        sample_x = torch.tensor(data["X_train_amp"][0], dtype=torch.float64)
        sample_w = {"weights": 0.01 * torch.randn(r, N_QUBITS, 3, dtype=torch.float64)}
        cm = decompose_and_count(trainer.qnode, (sample_x, sample_w))
        report[f"reup_R{r}"] = cm.to_dict()
        print(f"[circuit] reup_R{r}: {cm.to_dict()}", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "person4_circuit_metrics.json").write_text(json.dumps(report, indent=2))
    return report


def val_phase() -> dict:
    """Full runs, validation only. Freezes configs: all reup_R{2,3,4} + logreg at selected C."""
    data = load_data()
    all_rows = {}
    for r in R_VALUES:
        all_rows[f"reup_R{r}"] = run_reup(r, data, final=False)

    best_c, tuning = tune_logreg(data)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "person4_logreg_choice.json").write_text(json.dumps({"selected_C": best_c, "grid": tuning}, indent=2))
    all_rows["logreg"] = run_logreg(best_c, data, final=False)

    # Val-F1 table + selection rule (selection metric = mean val macro-F1 across 3 seeds).
    summary = {}
    for name, rows in all_rows.items():
        per_seed = [m["val_f1"] for m in rows]
        summary[name] = {"val_f1_per_seed": per_seed, "mean_val_f1": float(np.mean(per_seed)), "std_val_f1": float(np.std(per_seed))}
    best_q = max((f"reup_R{r}" for r in R_VALUES), key=lambda n: summary[n]["mean_val_f1"])
    report = {
        "selection_metric": "mean validation macro-F1 across seeds [42, 100, 2026]",
        "frozen_configs": [f"reup_R{r}" for r in R_VALUES] + [f"logreg(C={best_c})"],
        "best_quantum_by_val": best_q,
        "logreg": {"selected_C": best_c},
        "summary": summary,
    }
    (RESULTS / "person4_val_report.json").write_text(json.dumps(report, indent=2))

    lines = ["# Person 4 — validation report (configs frozen)", "",
             "Selection metric: mean validation macro-F1 across seeds [42, 100, 2026].", "",
             "| config | val_f1 seed42 | val_f1 seed100 | val_f1 seed2026 | mean |",
             "|---|---|---|---|---|"]
    for name in [f"reup_R{r}" for r in R_VALUES] + ["logreg"]:
        s = summary[name]
        lines.append(f"| {name} | {s['val_f1_per_seed'][0]:.6f} | {s['val_f1_per_seed'][1]:.6f} | {s['val_f1_per_seed'][2]:.6f} | {s['mean_val_f1']:.6f} |")
    lines += ["", f"Best quantum config by val: **{best_q}**. All configs frozen for one test-eval pass.",
              f"LogReg C selected on val only: **{best_c}**."]
    (RESULTS / "person4_val_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return report


def test_phase() -> None:
    """ONE test-eval pass per frozen config. Requires the frozen val report (no test access before freeze)."""
    report_path = RESULTS / "person4_val_report.json"
    if not report_path.exists():
        raise RuntimeError("No results/person4_val_report.json -> configs not frozen. Run val phase first; no test access before freeze.")
    report = json.loads(report_path.read_text())
    best_c = report["logreg"]["selected_C"]
    data = load_data()

    for r in R_VALUES:
        run_reup(r, data, final=True)
    run_logreg(best_c, data, final=True)

    # Consistency check: the final pass re-trains deterministically (same seed), so val_f1
    # must reproduce the val-phase values exactly.
    print("\n[consistency] val_f1 reproduction check (val phase vs final pass):", flush=True)
    import csv

    with open(RESULTS / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for name in [f"reup_R{r}" for r in R_VALUES] + ["logreg"]:
        val_rows = [r for r in rows if r["model_name"] == name and r["test_f1"] == ""]
        final_rows = [r for r in rows if r["model_name"] == name and r["test_f1"] != ""]
        for v, f_ in zip(val_rows, final_rows):
            same = v["val_f1"] == f_["val_f1"]
            print(f"  {name} seed={v['seed']}: val_f1 {v['val_f1']} vs {f_['val_f1']} -> {'MATCH' if same else 'MISMATCH'}", flush=True)


def smoke_phase() -> None:
    """1 seed, tiny data, NO test evaluation. Verifies circuit decomposition + CSV plumbing."""
    smoke_dir = RESULTS / "smoke"
    smoke_pred_dir = smoke_dir / "predictions"
    if smoke_dir.exists():
        import shutil

        shutil.rmtree(smoke_dir)
    smoke_pred_dir.mkdir(parents=True, exist_ok=True)
    set_output_dirs(results_dir=smoke_dir, predictions_dir=smoke_pred_dir)
    _reset_registered_models()

    data = load_data()
    tiny = {k: v[:120] if k.startswith(("X_train", "y_train")) else (v[:40] if k.startswith(("X_val", "y_val")) else v)
            for k, v in data.items()}
    print("Smoke: reup_R2, seed 42, 120 train / 40 val rows, max_epochs=2, final=False (NO test).", flush=True)
    rows = run_reup(2, tiny, final=False, seeds=[42], max_epochs=2, model_name="smoke_reup_R2",
                    models_dir=smoke_dir / "models")
    m = rows[0]
    assert m["test_acc"] == "" and m["test_f1"] == "" and m["test_roc_auc"] == "", "leakage guard failed"
    assert m["circuit_depth"] > 0 and m["two_qubit_gates"] > 0, "circuit metrics not computed"
    assert m["val_f1"] >= 0 and m["train_time_sec"] > 0
    assert not (smoke_pred_dir / "smoke_reup_R2_seed42.npy").exists(), "predictions written despite final=False"
    assert (smoke_dir / "models" / "smoke_reup_R2_seed42.pt").exists(), "state not saved"

    # LogReg smoke on the tiny subset (val only, in-memory)
    from sklearn.metrics import f1_score as sk_f1

    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf.fit(tiny["X_train_std"], tiny["y_train"])
    vp = clf.predict_proba(tiny["X_val_std"])[:, 1]
    vlog = sk_f1(tiny["y_val"], (vp >= DECISION_THRESHOLD).astype(int), average="macro")
    print(f"Smoke logreg: val_f1={vlog:.6f} (tiny subset)", flush=True)

    print("\nSMOKE PASSED: decomposition OK, CSV row written, test rows untouched, state saved.", flush=True)


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    phases = {"smoke": smoke_phase, "circuit-metrics": circuit_metrics_phase, "val": val_phase, "test": test_phase}
    if not argv or argv[0] not in phases:
        print(f"usage: run_person4.py {{{'|'.join(phases)}}}", flush=True)
        return 2
    phases[argv[0]]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
