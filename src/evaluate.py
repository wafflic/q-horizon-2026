#!/usr/bin/env python
"""
Phase 4 evaluation for Q//Horizon 2026.
Generates master table, figures, and serial timing benchmarks.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "metrics.csv"
METRICS = pd.read_csv(CSV_PATH)

# Contract columns
CSV_COLUMNS = [
    "model_name", "model_type", "encoding", "qubits", "num_features", "layers",
    "trainable_params", "circuit_depth", "two_qubit_gates", "train_time_sec",
    "seed", "val_f1", "test_acc", "test_f1", "test_roc_auc"
]

def aggregate_by_model(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean ± std across seeds for each model_name."""
    numeric_cols = ["trainable_params", "circuit_depth", "two_qubit_gates",
                    "train_time_sec", "val_f1", "test_acc", "test_f1", "test_roc_auc"]
    # Drop rows where test columns are empty (val-only rows)
    test_df = df.dropna(subset=["test_f1"]).copy()
    for c in ["test_acc", "test_f1", "test_roc_auc"]:
        test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

    agg = test_df.groupby("model_name").agg({
        "model_type": "first",
        "encoding": "first",
        "qubits": "first",
        "num_features": "first",
        "layers": "first",
        "trainable_params": "first",
        "circuit_depth": "first",
        "two_qubit_gates": "first",
        "train_time_sec": ["mean", "std"],
        "val_f1": ["mean", "std"],
        "test_acc": ["mean", "std"],
        "test_f1": ["mean", "std"],
        "test_roc_auc": ["mean", "std"],
    }).reset_index()

    # Flatten multi-index columns
    agg.columns = ["_".join(col).strip("_") for col in agg.columns.values]
    return agg


def print_master_table(agg: pd.DataFrame) -> None:
    """Print formatted master table to console and save CSV."""
    print("\n" + "="*120)
    print("MASTER RESULTS TABLE (mean ± std across seeds 42, 100, 2026)")
    print("="*120)
    for _, row in agg.iterrows():
        name = row["model_name"]
        mtype = row["model_type_first"]
        enc = row["encoding_first"]
        qubits = int(row["qubits_first"])
        params = int(row["trainable_params_first"])
        depth = int(row["circuit_depth_first"])
        two_q = int(row["two_qubit_gates_first"])
        time_m = row["train_time_sec_mean"]
        time_s = row["train_time_sec_std"]
        val_f1_m = row["val_f1_mean"]
        val_f1_s = row["val_f1_std"]
        test_acc_m = row["test_acc_mean"]
        test_acc_s = row["test_acc_std"]
        test_f1_m = row["test_f1_mean"]
        test_f1_s = row["test_f1_std"]
        test_auc_m = row["test_roc_auc_mean"]
        test_auc_s = row["test_roc_auc_std"]

        print(f"{name:>20} | {mtype:<8} | {enc:<14} | q={qubits} | params={params:>3} | depth={depth:>2} | 2q={two_q:>2} | "
              f"time={time_m:.1f}±{time_s:.1f}s | "
              f"valF1={val_f1_m:.4f}±{val_f1_s:.4f} | "
              f"testAcc={test_acc_m:.4f}±{test_acc_s:.4f} | "
              f"testF1={test_f1_m:.4f}±{test_f1_s:.4f} | "
              f"testAUC={test_auc_m:.4f}±{test_auc_s:.4f}")

    # Save to CSV
    out_path = RESULTS_DIR / "master_table.csv"
    agg.to_csv(out_path, index=False)
    print(f"\nSaved master table to {out_path}")


def generate_figures(agg: pd.DataFrame, df: pd.DataFrame) -> None:
    """Generate the 4 required figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300

    # Filter to test-eval rows only
    test_df = df.dropna(subset=["test_f1"]).copy()
    for c in ["test_f1", "test_roc_auc", "test_acc"]:
        test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

    # Figure 1: Hero Plot — Test Macro F1 vs Circuit Depth (or 2q gates)
    fig, ax = plt.subplots(figsize=(10, 6))
    quantum = agg[agg["model_type_first"] == "quantum"].copy()
    classical = agg[agg["model_type_first"] == "classical"].copy()

    # Quantum models: size by qubits, color by encoding
    encodings = quantum["encoding_first"].unique()
    colors = plt.cm.Set2(np.linspace(0, 1, len(encodings)))
    enc_color = dict(zip(encodings, colors))

    for enc in encodings:
        sub = quantum[quantum["encoding_first"] == enc]
        ax.scatter(sub["two_qubit_gates_first"], sub["test_f1_mean"],
                   s=sub["qubits_first"] * 50, c=[enc_color[enc]], label=enc, alpha=0.8, edgecolors="k", linewidth=0.5)

    # Classical reference lines
    for _, row in classical.iterrows():
        ax.axhline(row["test_f1_mean"], color="gray", linestyle="--", alpha=0.5)
        ax.text(0.5, row["test_f1_mean"], f"  {row['model_name']}: {row['test_f1_mean']:.3f}",
                va="bottom", ha="left", fontsize=8, color="gray")

    ax.set_xlabel("Two-Qubit Gate Count (decomposed)")
    ax.set_ylabel("Test Macro F1 (mean across 3 seeds)")
    ax.set_title("Figure 1: Test Macro F1 vs. Circuit Complexity (2-Qubit Gates)")
    ax.legend(title="Encoding", loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_f1_vs_gates.png")
    fig.savefig(FIGURES_DIR / "fig1_f1_vs_gates.pdf")
    plt.close(fig)

    # Figure 2: Grouped bar chart — Macro F1 and ROC-AUC with error bars
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    models_order = list(agg["model_name"])
    x_pos = np.arange(len(models_order))
    width = 0.35

    # Macro F1
    f1_means = [agg[agg["model_name"] == m]["test_f1_mean"].values[0] for m in models_order]
    f1_stds = [agg[agg["model_name"] == m]["test_f1_std"].values[0] for m in models_order]
    colors_bar = ["steelblue" if agg[agg["model_name"] == m]["model_type_first"].values[0] == "quantum" else "coral"
                  for m in models_order]
    axes[0].bar(x_pos, f1_means, width, yerr=f1_stds, capsize=3, color=colors_bar, alpha=0.8, edgecolor="k")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(models_order, rotation=45, ha="right", fontsize=9)
    axes[0].set_ylabel("Test Macro F1")
    axes[0].set_title("Figure 2a: Test Macro F1 (mean ± std)")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, alpha=0.3, axis="y")

    # ROC-AUC
    auc_means = [agg[agg["model_name"] == m]["test_roc_auc_mean"].values[0] for m in models_order]
    auc_stds = [agg[agg["model_name"] == m]["test_roc_auc_std"].values[0] for m in models_order]
    axes[1].bar(x_pos, auc_means, width, yerr=auc_stds, capsize=3, color=colors_bar, alpha=0.8, edgecolor="k")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(models_order, rotation=45, ha="right", fontsize=9)
    axes[1].set_ylabel("Test ROC-AUC")
    axes[1].set_title("Figure 2b: Test ROC-AUC (mean ± std)")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3, axis="y")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="steelblue", label="Quantum"), Patch(facecolor="coral", label="Classical")]
    fig.legend(handles=legend_elements, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_f1_auc_bars.png")
    fig.savefig(FIGURES_DIR / "fig2_f1_auc_bars.pdf")
    plt.close(fig)

    # Figure 3: Wall-clock training time & convergence comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # Time by qubit width
    quantum_agg = agg[agg["model_type_first"] == "quantum"].copy()
    quantum_agg["qubit_width"] = quantum_agg["qubits_first"]
    time_by_qubits = quantum_agg.groupby("qubit_width").agg({"train_time_sec_mean": "mean", "train_time_sec_std": "mean"}).reset_index()
    axes[0].bar(time_by_qubits["qubit_width"], time_by_qubits["train_time_sec_mean"],
                yerr=time_by_qubits["train_time_sec_std"], capsize=4, color="steelblue", alpha=0.7)
    axes[0].set_xlabel("Qubit Count")
    axes[0].set_ylabel("Mean Training Time (s)")
    axes[0].set_title("Figure 3a: Training Time vs. Qubit Width")
    axes[0].grid(True, alpha=0.3, axis="y")

    # Time by model (all)
    axes[1].barh(models_order, [agg[agg["model_name"] == m]["train_time_sec_mean"].values[0] for m in models_order],
                 xerr=[agg[agg["model_name"] == m]["train_time_sec_std"].values[0] for m in models_order],
                 capsize=3, color=colors_bar, alpha=0.8, edgecolor="k")
    axes[1].set_xlabel("Training Time (s)")
    axes[1].set_title("Figure 3b: Training Time by Model (serial runs)")
    axes[1].grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_training_time.png")
    fig.savefig(FIGURES_DIR / "fig3_training_time.pdf")
    plt.close(fig)

    # Figure 4: Overlaid ROC curves + confusion matrices (best quantum vs best classical)
    from sklearn.metrics import roc_curve, confusion_matrix

    # Find best quantum and best classical by mean test F1
    best_quantum = quantum.loc[quantum["test_f1_mean"].idxmax(), "model_name"]
    best_classical = classical.loc[classical["test_f1_mean"].idxmax(), "model_name"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # ROC curves for all 3 seeds of best quantum vs best classical
    for model_name, label, color in [(best_quantum, f"Best Quantum ({best_quantum})", "steelblue"),
                                      (best_classical, f"Best Classical ({best_classical})", "coral")]:
        for seed in [42, 100, 2026]:
            pred_path = RESULTS_DIR / "predictions" / f"{model_name}_seed{seed}.npy"
            if not pred_path.exists():
                continue
            y_score = np.load(pred_path)
            # Load true labels from data_splits
            d = np.load("data/processed/data_splits.npz", allow_pickle=True)
            y_true = d["y_test"]
            fpr, tpr, _ = roc_curve(y_true, y_score)
            axes[0, 0].plot(fpr, tpr, color=color, alpha=0.3, linewidth=1)
        # Mean curve
        mean_tpr = np.zeros(100)
        mean_fpr = np.linspace(0, 1, 100)
        for seed in [42, 100, 2026]:
            pred_path = RESULTS_DIR / "predictions" / f"{model_name}_seed{seed}.npy"
            if not pred_path.exists():
                continue
            y_score = np.load(pred_path)
            d = np.load("data/processed/data_splits.npz", allow_pickle=True)
            y_true = d["y_test"]
            fpr, tpr, _ = roc_curve(y_true, y_score)
            mean_tpr += np.interp(mean_fpr, fpr, tpr)
        mean_tpr /= 3
        axes[0, 0].plot(mean_fpr, mean_tpr, color=color, label=f"{label} (mean)", linewidth=2)

    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].set_title("Figure 4a: ROC Curves (Best Quantum vs Best Classical)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Confusion matrices (seed 42)
    for idx, (model_name, label) in enumerate([(best_quantum, "Best Quantum"), (best_classical, "Best Classical")]):
        pred_path = RESULTS_DIR / "predictions" / f"{model_name}_seed42.npy"
        if pred_path.exists():
            y_score = np.load(pred_path)
            d = np.load("data/processed/data_splits.npz", allow_pickle=True)
            y_true = d["y_test"]
            y_pred = (y_score >= 0.5).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            im = axes[1, idx].imshow(cm, cmap="Blues")
            axes[1, idx].set_xticks([0, 1], ["Unstable", "Stable"])
            axes[1, idx].set_yticks([0, 1], ["Unstable", "Stable"])
            for (r, c), v in np.ndenumerate(cm):
                axes[1, idx].text(c, r, str(v), ha="center", va="center",
                                  color="white" if v > cm.max() / 2 else "black")
            fig.colorbar(im, ax=axes[1, idx], fraction=0.046)
            axes[1, idx].set_title(f"Figure 4{chr(98+idx)}: Confusion Matrix — {label}")
            axes[1, idx].set_xlabel("Predicted")
            axes[1, idx].set_ylabel("True")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_roc_confusion.png")
    fig.savefig(FIGURES_DIR / "fig4_roc_confusion.pdf")
    plt.close(fig)

    print(f"\nFigures saved to {FIGURES_DIR}/")


def run_serial_timing_benchmarks() -> None:
    """Run serial timing benchmarks (one at a time) for fair comparison."""
    print("\n" + "="*60)
    print("SERIAL TIMING BENCHMARKS (one at a time, same machine)")
    print("="*60)

    import time
    import torch
    import sys
    sys.path.insert(0, "src")

    from vqc_trainer import VQCTrainer
    import pennylane as qml
    from circuit_metrics import decompose_and_count
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    d = np.load("data/processed/data_splits.npz", allow_pickle=True)
    X_train_std = d["X_train_std"]
    y_train = d["y_train"]
    X_val_std = d["X_val_std"]
    y_val = d["y_val"]
    X_test_std = d["X_test_std"]
    y_test = d["y_test"]
    X_train_amp = d["X_train_amp"]
    X_val_amp = d["X_val_amp"]
    X_test_amp = d["X_test_amp"]

    results = []

    # Classical benchmarks (serial)
    print("\nClassical baselines (serial, 3 seeds each):")
    for name, clf_factory in [
        ("logreg", lambda seed: LogisticRegression(C=1.0, random_state=seed, max_iter=1000)),
        ("rf", lambda seed: RandomForestClassifier(n_estimators=100, max_depth=None, random_state=seed)),
        ("svm", lambda seed: SVC(C=100, gamma=0.01, probability=True, random_state=seed)),
    ]:
        times = []
        for seed in [42, 100, 2026]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            clf = clf_factory(seed)
            t0 = time.perf_counter()
            clf.fit(X_train_std, y_train)
            times.append(time.perf_counter() - t0)
        results.append((name, np.mean(times), np.std(times)))
        print(f"  {name}: {np.mean(times):.3f} ± {np.std(times):.3f} s")

    # Quantum benchmarks (serial) - one representative config per family
    print("\nQuantum configs (serial, 1 seed each for speed):")
    import json
    top8 = json.load(open("data/processed/top8_features.json"))["top8_indices"]

    def amp(name):
        return d[f"X_{name}_amp"]

    # angle trains on the MI top-8 columns (matches scripts/run_person1.py)
    angle_data = (amp("train")[:, top8], amp("val")[:, top8], amp("test")[:, top8])
    full_amp = (amp("train"), amp("val"), amp("test"))

    def angle_build(x, w):
        qml.AngleEmbedding(features=x, wires=range(8), rotation="Y")
        qml.StronglyEntanglingLayers(weights=w["weights"], wires=range(8))

    from vqc_trainer import _feat

    def dense_build(x, w):
        for q in range(6):
            qml.RY(_feat(x, q), wires=q)
        for k in range(5):
            qml.RZ(_feat(x, 6 + k), wires=k)
        qml.StronglyEntanglingLayers(weights=w["weights"], wires=range(6))

    def amp_build(x, w):
        qml.AmplitudeEmbedding(x, wires=range(4), pad_with=0.0, normalize=True)
        qml.StronglyEntanglingLayers(weights=w["weights"], wires=range(4))

    def reup_build(x, w):
        for q in range(4):
            qml.RY(_feat(x, q), wires=q)
        for k in range(4):
            qml.RZ(_feat(x, 4 + k), wires=k)
        for k in range(3):
            qml.RX(_feat(x, 8 + k), wires=k)
        qml.StronglyEntanglingLayers(weights=w["weights"], wires=range(4))

    quantum_configs = [
        ("angle_L2", 8, 8, {"weights": (2, 8, 3)}, angle_data, angle_build),
        ("dense_L2", 6, 11, {"weights": (2, 6, 3)}, full_amp, dense_build),
        ("amp_L2", 4, 11, {"weights": (2, 4, 3)}, full_amp, amp_build),
        ("reup_R2", 4, 11, {"weights": (2, 4, 3)}, full_amp, reup_build),
    ]

    for name, n_qubits, n_feats, weight_shapes, (Xtr, Xva, Xte), build_fn in quantum_configs:
        # build_fn already applies operations; qnode will add the final expval
        build_circuit = build_fn

        trainer = VQCTrainer(
            n_qubits=n_qubits,
            build_circuit=build_circuit,
            model_name=f"timing_{name}",
            model_type="quantum",
            encoding="timing",
            num_features=n_feats,
            layers=2,
            weight_shapes=weight_shapes,
        )

        # Run seed 42 only for timing
        torch.manual_seed(42)
        np.random.seed(42)
        t0 = time.perf_counter()
        trainer.run_seed(42, Xtr, d["y_train"], Xva, d["y_val"],
                         Xte, d["y_test"], final=False, max_epochs=5)
        elapsed = time.perf_counter() - t0
        results.append((f"quantum_{name}", elapsed, 0))
        print(f"  quantum_{name}: {elapsed:.2f} s (5 epochs, seed 42)")

    # Save timing results
    timing_df = pd.DataFrame(results, columns=["model", "time_sec", "time_std"])
    timing_df.to_csv(RESULTS_DIR / "serial_timing_benchmarks.csv", index=False)
    print(f"\nTiming benchmarks saved to {RESULTS_DIR}/serial_timing_benchmarks.csv")

    # Remove timing rows from metrics.csv (they contaminate the 60-row contract)
    metrics_df = pd.read_csv(RESULTS_DIR / "metrics.csv")
    metrics_df = metrics_df[~metrics_df["model_name"].str.startswith("timing_")]
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    print(f"Cleaned metrics.csv: {len(metrics_df)} rows (timing rows removed)")


def main():
    print("Phase 4 Evaluation: Generating master table and figures...")

    agg = aggregate_by_model(METRICS)
    print_master_table(agg)
    generate_figures(agg, METRICS)
    run_serial_timing_benchmarks()

    print("\n" + "="*60)
    print("PHASE 4 COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
