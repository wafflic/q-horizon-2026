"""
Phase 2-C models for Q//Horizon 2026 (task C).

QUANTUM: 4-qubit amplitude-encoding VQC (AmpEmbedding 11 feats -> pad 16 amps
on 4 wires + StronglyEntanglingLayers L=2/3/4), shared VQCTrainer protocol.
CLASSICAL: tuned RBF-SVM (sklearn SVC) on the same 11 features, grid search
on VALIDATION only, selected by mean val macro-F1 across seeds 42/100/2026.

Contract: docs/contract.md. Test rows are ONLY evaluated with final=True.
Outputs: results/metrics.csv, results/predictions/*.npy, results/models/*.pt
and results/models/*.pkl, plus results/circuit_metrics_person3.json and
results/val_summary_person3.json for coordinator review.

Usage (worktree root):
    python src/person3_models.py --phase all
    python src/person3_models.py --phase val
    python src/person3_models.py --phase final
"""
import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.metrics import f1_score
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))

from circuit_metrics import decompose_and_count, verify_decomposition
from vqc_trainer import (
    METRICS_CSV,
    SEEDS,
    VQCTrainer,
    _reset_registered_models,
    run_classical_baseline,
    set_output_dirs,
)

N_QUBITS = 4
NUM_FEATURES = 11
RESULTS_DIR = Path("results")
MODELS_DIR = RESULTS_DIR / "models"
CIRCUIT_JSON = RESULTS_DIR / "circuit_metrics_person3.json"
VAL_SUMMARY_JSON = RESULTS_DIR / "val_summary_person3.json"
TUNING_CSV = RESULTS_DIR / "tuning_rbf_svm.csv"
C_GRID = [0.1, 1, 10, 100]
GAMMA_GRID = ["scale", 0.01, 0.1, 1, 10]
TRAINERS = {}


def _load_data():
    d = np.load("data/processed/data_splits.npz", allow_pickle=True)
    return (
        d["X_train_std"], d["y_train"],
        d["X_val_std"], d["y_val"],
        d["X_test_std"], d["y_test"],
    )


def _make_build(layers, captured):
    def build(x, weights):
        qml.AmplitudeEmbedding(features=x, wires=range(N_QUBITS), pad_with=0.0, normalize=True)
        qml.StronglyEntanglingLayers(weights=weights["weights"], wires=range(N_QUBITS))
        captured["last_weights"] = {k: v.detach().clone() for k, v in weights.items()}

    return build


def _get_trainer(layers, captured):
    name = f"amp_L{layers}"
    if name not in TRAINERS:
        TRAINERS[name] = VQCTrainer(
            n_qubits=N_QUBITS,
            build_circuit=_make_build(layers, captured),
            model_name=name,
            model_type="quantum",
            encoding="amplitude",
            num_features=NUM_FEATURES,
            layers=layers,
            weight_shapes={"weights": (layers, N_QUBITS, 3)},
        )
    return TRAINERS[name]


def _metric_extractor(layers):
    # Mirror VQCTrainer's exact setup (torch qnode, same weight init with
    # manual_seed(42)) so depth/2q-gates match the CSV rows bit-for-bit.
    dev = qml.device("default.qubit", wires=N_QUBITS)
    L = layers

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, weights):
        qml.AmplitudeEmbedding(features=x, wires=range(N_QUBITS), pad_with=0.0, normalize=True)
        qml.StronglyEntanglingLayers(weights=weights["weights"], wires=range(N_QUBITS))
        return qml.expval(qml.PauliZ(0))

    shape = qml.StronglyEntanglingLayers.shape(n_layers=L, n_wires=N_QUBITS)

    def extract(x):
        torch.manual_seed(42)
        w = {"weights": torch.nn.Parameter(0.01 * torch.randn(*shape, dtype=torch.float64))}
        x = torch.tensor(np.asarray(x), dtype=torch.float64)
        return decompose_and_count(circuit, (x, w))

    return extract


def phase_smoke():
    smoke = RESULTS_DIR / "smoke_p3"
    preds = smoke / "predictions"
    if smoke.exists():
        import shutil
        shutil.rmtree(smoke)
    preds.mkdir(parents=True, exist_ok=True)
    set_output_dirs(results_dir=smoke, predictions_dir=preds)
    _reset_registered_models()

    Xtr, ytr, Xva, yva, Xte, yte = _load_data()
    Xtr, ytr, Xva, yva = Xtr[:200], ytr[:200], Xva[:50], yva[:50]

    print("[smoke] 4q amplitude VQC, L=2, seed=42, max_epochs=3, final=False")
    captured = {}
    trainer = VQCTrainer(
        n_qubits=N_QUBITS,
        build_circuit=_make_build(2, captured),
        model_name="smoke_amp_L2",
        model_type="quantum",
        encoding="amplitude",
        num_features=NUM_FEATURES,
        layers=2,
        weight_shapes={"weights": (2, N_QUBITS, 3)},
    )
    t0 = time.perf_counter()
    m = trainer.run_seed(42, Xtr, ytr, Xva, yva, Xte, yte, final=False, max_epochs=3)
    print(f"[smoke] quantum done in {time.perf_counter()-t0:.1f}s: {m}")
    assert m["test_acc"] == "" and m["test_f1"] == "" and m["test_roc_auc"] == ""
    assert not (preds / "smoke_amp_L2_seed42.npy").exists()

    print("[smoke] RBF-SVM tiny fit, val-only scoring")
    svm = SVC(C=1, gamma="scale", kernel="rbf", probability=True, random_state=42).fit(Xtr, ytr)
    val_f1 = f1_score(yva, (svm.predict_proba(Xva)[:, 1] >= 0.5).astype(int), average="macro")
    print(f"[smoke] svm val macro-F1 = {val_f1:.4f}")
    assert 0.0 <= val_f1 <= 1.0
    print("[smoke] PASSED (no test rows touched, no predictions written)")


def phase_metrics():
    Xtr, *_ = _load_data()
    sample = Xtr[0]
    out = {}
    for layers in (2, 3, 4):
        extract = _metric_extractor(layers)
        m = extract(sample)
        verify_decomposition(m)
        assert "AmplitudeEmbedding" not in m.gate_inventory
        assert "MottonenStatePreparation" not in m.gate_inventory
        out[f"amp_L{layers}"] = {
            **m.to_dict(),
            "amplitude_embedding_decomposed_ok": True,
        }
        print(f"[metrics] amp_L{layers}: depth={m.depth} 2q={m.two_qubit_gates} "
              f"inventory={m.gate_inventory} decomposed_ok={m.decomposed_ok}")
    RESULTS_DIR.mkdir(exist_ok=True)
    CIRCUIT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[metrics] saved {CIRCUIT_JSON}")


def phase_val():
    _reset_registered_models()
    Xtr, ytr, Xva, yva, Xte, yte = _load_data()

    print("=== QUANTUM VALIDATION RUNS (final=False; test rows never touched) ===")
    val_rows = []
    for layers in (2, 3, 4):
        captured = {}
        trainer = _get_trainer(layers, captured)
        for seed in SEEDS:
            m = trainer.run_seed(seed, Xtr, ytr, Xva, yva, Xte, yte, final=False)
            val_rows.append(m)
            print(f"[val] {m['model_name']} seed={seed} val_f1={m['val_f1']:.4f}")

    print("=== RBF-SVM GRID SEARCH ON VALIDATION (3 seeds) ===")
    tuning = []
    for C in C_GRID:
        for gamma in GAMMA_GRID:
            f1s = []
            for seed in SEEDS:
                svm = SVC(C=C, gamma=gamma, kernel="rbf", probability=True, random_state=seed)
                svm.fit(Xtr, ytr)
                val_f1 = f1_score(yva, (svm.predict_proba(Xva)[:, 1] >= 0.5).astype(int), average="macro")
                f1s.append(val_f1)
            tuning.append({
                "C": C,
                "gamma": str(gamma),
                "val_f1_seed42": f1s[0],
                "val_f1_seed100": f1s[1],
                "val_f1_seed2026": f1s[2],
                "mean_val_f1": float(np.mean(f1s)),
            })
            print(f"[tune] C={C} gamma={gamma} mean_val_f1={np.mean(f1s):.4f} per-seed={np.round(f1s, 4)}")

    with open(TUNING_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tuning[0].keys()))
        w.writeheader()
        w.writerows(tuning)

    gamma_order = {"scale": 0, "0.01": 1, "0.1": 2, "1": 3, "10": 4}
    best = min(tuning, key=lambda r: (-r["mean_val_f1"], r["C"], gamma_order[r["gamma"]]))
    identical = best["val_f1_seed42"] == best["val_f1_seed100"] == best["val_f1_seed2026"]
    print(f"[freeze] selected RBF-SVM: C={best['C']} gamma={best['gamma']} mean_val_f1={best['mean_val_f1']:.4f}")
    print(f"[freeze] classical val_f1 identical across seeds: {identical}")

    RESULTS_DIR.mkdir(exist_ok=True)
    summary = {
        "selection_rule": "mean validation macro-F1 across seeds 42/100/2026; "
                         "ties broken by smaller C, then gamma order 'scale',0.01,0.1,1,10",
        "quantum_val_f1": {name: {str(s): next(r["val_f1"] for r in val_rows
                                                    if r["model_name"] == name and r["seed"] == s)
                                    for s in SEEDS}
                           for name in ("amp_L2", "amp_L3", "amp_L4")},
        "rbf_svm_grid": tuning,
        "rbf_svm_selected": {"C": best["C"], "gamma": best["gamma"],
                             "mean_val_f1": best["mean_val_f1"]},
        "rbf_svm_val_f1_identical_across_seeds": identical,
    }
    VAL_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[freeze] saved {VAL_SUMMARY_JSON}")
    print("CONFIGS FROZEN: amp_L2, amp_L3, amp_L4 (L per task) + rbf_svm "
          f"(C={best['C']}, gamma={best['gamma']}).")


def phase_final():
    _reset_registered_models()
    Xtr, ytr, Xva, yva, Xte, yte = _load_data()

    print("=== FINAL TEST-EVAL PASS (one pass per frozen config, final=True) ===")
    for layers in (2, 3, 4):
        captured = {}
        trainer = _get_trainer(layers, captured)
        for seed in SEEDS:
            m = trainer.run_seed(seed, Xtr, ytr, Xva, yva, Xte, yte, final=True)
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            state = {
                "model_name": f"amp_L{layers}",
                "seed": seed,
                "layers": layers,
                "weights": captured["last_weights"]["weights"],
                "output_scale": trainer.output_scale.detach(),
                "output_bias": trainer.output_bias.detach(),
                "weight_shapes": trainer.weight_shapes,
            }
            torch.save(state, MODELS_DIR / f"amp_L{layers}_seed{seed}.pt")
            print(f"[final] {m['model_name']} seed={seed} val_f1={m['val_f1']:.4f} "
                  f"test_acc={m['test_acc']} test_f1={m['test_f1']} test_auc={m['test_roc_auc']}")

    tuning = list(csv.DictReader(open(TUNING_CSV)))
    gamma_order = {"scale": 0, "0.01": 1, "0.1": 2, "1": 3, "10": 4}
    best = min(tuning, key=lambda r: (-float(r["mean_val_f1"]), float(r["C"]),
                                       gamma_order[r["gamma"]]))
    C = float(best["C"])
    gamma = "scale" if best["gamma"] == "scale" else float(best["gamma"])

    def svm_factory(seed):
        return SVC(C=C, gamma=gamma, kernel="rbf", probability=True, random_state=seed)

    print(f"=== RBF-SVM FINAL: C={C} gamma={gamma} (frozen on val) ===")
    m = run_classical_baseline(
        model_name="rbf_svm",
        model_type="classical",
        encoding="none",
        clf_factory=svm_factory,
        X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, X_test=Xte, y_test=yte,
        num_features=NUM_FEATURES,
        final=True,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        svm = svm_factory(seed)
        svm.fit(Xtr, ytr)
        with open(MODELS_DIR / f"rbf_svm_seed{seed}.pkl", "wb") as f:
            pickle.dump(svm, f)
    print(f"[final] rbf_svm seeds={SEEDS} test metrics written; models saved to {MODELS_DIR}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["smoke", "metrics", "val", "final", "all"], default="all")
    args = p.parse_args()
    if args.phase in ("smoke", "all"):
        phase_smoke()
    if args.phase in ("metrics", "all"):
        phase_metrics()
    if args.phase in ("val", "all"):
        phase_val()
    if args.phase in ("final", "all"):
        phase_final()


if __name__ == "__main__":
    main()
