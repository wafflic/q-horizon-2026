#!/usr/bin/env python
"""
Person 1 (Task A) runner — Q//Horizon 2026 Phase 2-A.

Flow: smoke (no test) -> full train runs (val only) -> freeze report (val-F1 table +
selection rule) -> ONE test-eval pass per frozen config -> save state/predictions.

Quantum configs (both frozen, no selection): angle_L2, angle_L3 (8 qubits, 3 seeds each).
Classical: Random Forest, tuned on VAL over n_estimators x max_depth, selected by mean
val macro-F1, then run across the 3 seeds (model_name "rf").

Run with the shared venv python from the worktree root. results/ is gitignored.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from person1_models import make_angle_build, StateSavingVQCTrainer, MODELS_DIR  # noqa: E402
from vqc_trainer import (  # noqa: E402
    SEEDS, run_classical_baseline, set_output_dirs, _reset_registered_models,
)
import circuit_metrics  # noqa: E402

RESULTS = Path("results")
DATA = Path("data/processed/data_splits.npz")
TOP8 = Path("data/processed/top8_features.json")
N_QUBITS = 8
N_FEATURES_Q = 8
N_FEATURES_C = 11


def load_data():
    d = np.load(DATA, allow_pickle=True)
    top8 = json.load(open(TOP8))["top8_indices"]
    Xq = {s: d[f"X_{s}_amp"][:, top8] for s in ("train", "val", "test")}
    Xc = {s: d[f"X_{s}_std"] for s in ("train", "val", "test")}
    y = {s: d[f"y_{s}"] for s in ("train", "val", "test")}
    return Xq, Xc, y


def circuit_metrics_report():
    """Decomposed depth / 2q-gate / inventory for both angle configs."""
    report = {}
    for L in (2, 3):
        build = make_angle_build(N_QUBITS)
        extract = circuit_metrics.make_metric_extractor(
            n_qubits=N_QUBITS, build_circuit=build,
            weight_shapes={"weights": (L, N_QUBITS, 3)},
        )
        x = np.random.RandomState(0).rand(N_FEATURES_Q)
        w = np.random.RandomState(0).randn(L, N_QUBITS, 3)
        m = extract(x, {"weights": w})
        circuit_metrics.verify_decomposition(m)
        report[f"angle_L{L}"] = m.to_dict()
    return report


def tune_rf(Xc, y):
    """Grid search RF on VAL only (3 seeds), select by mean val macro-F1."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    grid = [(n, d) for n in (100, 200, 300) for d in (None, 8, 12, 16)]
    table = []
    best = None
    for n_est, depth in grid:
        f1s = []
        for seed in SEEDS:
            clf = RandomForestClassifier(n_estimators=n_est, max_depth=depth, random_state=seed)
            clf.fit(Xc["train"], y["train"])
            probs = clf.predict_proba(Xc["val"])[:, 1]
            f1s.append(f1_score(y["val"], (probs >= 0.5).astype(int), average="macro"))
        mean_f1 = float(np.mean(f1s))
        table.append((n_est, depth, mean_f1, f1s))
        if best is None or mean_f1 > best[2]:
            best = (n_est, depth, mean_f1)
    return best, table


def save_rf_states(best_n, best_depth, Xc, y):
    import pickle
    from sklearn.ensemble import RandomForestClassifier
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        clf = RandomForestClassifier(n_estimators=best_n, max_depth=best_depth, random_state=seed)
        clf.fit(Xc["train"], y["train"])
        with open(MODELS_DIR / f"rf_seed{seed}.pkl", "wb") as f:
            pickle.dump({"model_name": "rf", "seed": seed, "n_estimators": best_n,
                         "max_depth": best_depth, "clf": clf}, f)


def main():
    t_start = time.perf_counter()
    if RESULTS.exists():
        shutil.rmtree(RESULTS)
    set_output_dirs(results_dir=RESULTS, predictions_dir=RESULTS / "predictions")

    print("=== SMOKE (1 seed, tiny, NO test) ===")
    _reset_registered_models()
    smoke_dir = RESULTS / "smoke"
    set_output_dirs(results_dir=smoke_dir, predictions_dir=smoke_dir / "predictions")
    Xq, Xc, y = load_data()
    smoke = StateSavingVQCTrainer(
        n_qubits=N_QUBITS, build_circuit=make_angle_build(N_QUBITS),
        model_name="smoke_angle", model_type="quantum", encoding="angle",
        num_features=N_FEATURES_Q, layers=2, weight_shapes={"weights": (2, N_QUBITS, 3)},
    )
    sm = smoke.run_seed(seed=42, X_train=Xq["train"][:120], y_train=y["train"][:120],
                        X_val=Xq["val"][:40], y_val=y["val"][:40],
                        X_test=Xq["test"][:10], y_test=y["test"][:10],
                        final=False, max_epochs=2)
    assert sm["test_f1"] == "", "smoke leaked test!"
    print(f"smoke ok: val_f1={sm['val_f1']} (test not evaluated)")

    # Reset for the real run (fresh registry + output dirs).
    _reset_registered_models()
    set_output_dirs(results_dir=RESULTS, predictions_dir=RESULTS / "predictions")

    print("\n=== CIRCUIT METRICS (decomposed) ===")
    cm = circuit_metrics_report()
    print(json.dumps(cm, indent=2))

    # ---- VAL PHASE (no test) ----
    print("\n=== VAL PHASE (final=False, test NOT touched) ===")
    val_table = {}
    trainers = {}
    for L in (2, 3):
        name = f"angle_L{L}"
        tr = StateSavingVQCTrainer(
            n_qubits=N_QUBITS, build_circuit=make_angle_build(N_QUBITS),
            model_name=name, model_type="quantum", encoding="angle",
            num_features=N_FEATURES_Q, layers=L, weight_shapes={"weights": (L, N_QUBITS, 3)},
        )
        trainers[name] = tr
        f1s = []
        for seed in SEEDS:
            m = tr.run_seed(seed=seed, X_train=Xq["train"], y_train=y["train"],
                            X_val=Xq["val"], y_val=y["val"],
                            X_test=Xq["test"], y_test=y["test"], final=False)
            f1s.append(m["val_f1"])
            print(f"  {name} seed{seed}: val_f1={m['val_f1']} depth={m['circuit_depth']} 2q={m['two_qubit_gates']}")
        val_table[name] = f1s

    best_rf, rf_table = tune_rf(Xc, y)
    print("\n  RF tuning (val macro-F1, mean over seeds):")
    for n_est, depth, mean_f1, f1s in rf_table:
        tag = "  <-- SELECTED" if (n_est, depth) == (best_rf[0], best_rf[1]) else ""
        print(f"    n_estimators={n_est:<3} max_depth={str(depth):<4} mean_val_f1={mean_f1:.6f} "
              f"per_seed={[round(v,4) for v in f1s]}{tag}")

    print("\n=== FREEZE: val-F1 table + selection rule ===")
    print("  Selection = mean validation macro-F1 across seeds 42/100/2026.")
    for name, f1s in val_table.items():
        print(f"  {name}: per_seed={[round(v,4) for v in f1s]} mean={np.mean(f1s):.6f} (FROZEN, both L reported)")
    print(f"  rf: SELECTED n_estimators={best_rf[0]} max_depth={best_rf[1]} mean_val_f1={best_rf[2]:.6f}")

    # ---- TEST PHASE (ONE pass per frozen config) ----
    print("\n=== TEST PHASE (final=True, single pass) ===")
    test_rows = {}
    for L in (2, 3):
        name = f"angle_L{L}"
        tr = trainers[name]
        rows = []
        for seed in SEEDS:
            m = tr.run_seed(seed=seed, X_train=Xq["train"], y_train=y["train"],
                            X_val=Xq["val"], y_val=y["val"],
                            X_test=Xq["test"], y_test=y["test"], final=True)
            rows.append(m)
            print(f"  {name} seed{seed}: test_acc={m['test_acc']} test_f1={m['test_f1']} test_roc_auc={m['test_roc_auc']}")
        test_rows[name] = rows

    from sklearn.ensemble import RandomForestClassifier
    rf_metrics = run_classical_baseline(
        model_name="rf", model_type="classical", encoding="none",
        clf_factory=lambda seed: RandomForestClassifier(
            n_estimators=best_rf[0], max_depth=best_rf[1], random_state=seed),
        X_train=Xc["train"], y_train=y["train"], X_val=Xc["val"], y_val=y["val"],
        X_test=Xc["test"], y_test=y["test"], num_features=N_FEATURES_C, final=True,
    )
    save_rf_states(best_rf[0], best_rf[1], Xc, y)
    test_rows["rf"] = rf_metrics
    for m in rf_metrics:
        print(f"  rf seed{m['seed']}: val_f1={m['val_f1']} test_acc={m['test_acc']} "
              f"test_f1={m['test_f1']} test_roc_auc={m['test_roc_auc']}")

    print("\n=== PRODUCED FILES ===")
    for p in sorted(RESULTS.rglob("*")):
        if p.is_file():
            print(f"  {p.as_posix()}")

    print(f"\nTotal wall-time: {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
