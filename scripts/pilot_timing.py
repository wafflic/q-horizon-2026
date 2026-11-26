#!/usr/bin/env python
"""
MEASURED timing pilot for Q//Horizon 2026 Phase 1.
Adapted from Phase 0 audit script (branch wafflic/phase0-audit, scratch/audit/pilot_timing.py).
Credit: original pilot by Phase 0 audit team.

Measures sec/epoch for:
  - 4q angle, 6q dense angle, 8q angle, 4q amplitude
  - Classical: LogReg, RF 100 trees, RBF SVC
Projects full matrix runtime.
"""
import json
import time
import numpy as np
import torch
from pathlib import Path

import pennylane as qml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

# Load frozen data
data = np.load("data/processed/data_splits.npz", allow_pickle=True)
X_train = data["X_train_std"]
y_train = data["y_train"]
X_val = data["X_val_std"]
y_val = data["y_val"]
X_train_amp = data["X_train_amp"]

# Top-8 MI indices
with open("data/processed/top8_features.json") as f:
    mi_info = json.load(f)
top8 = np.array(mi_info["top8_indices"])

# Seeds
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_default_dtype(torch.float64)

# --- Quantum timing ---
results = {}

def train_vqc(name, build, n_qubits, Xfeat, epochs=3, batch=32, lr=0.01):
    dev = qml.device("default.qubit", wires=n_qubits)
    weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=2, n_wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def qnode(x, w):
        build(x, w)
        return qml.expval(qml.PauliZ(0))

    t0 = time.perf_counter()
    w = 0.01 * torch.randn(*weight_shape)
    opt = torch.optim.Adam([w.requires_grad_(True)], lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xfeat, dtype=torch.float64)
    yt = torch.tensor(y_train, dtype=torch.float64)
    build_wall = time.perf_counter() - t0

    ep_times = []
    for ep in range(epochs):
        t_ep = time.perf_counter()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            # Batched execution (matches src/vqc_trainer.py Phase 1 trainer)
            logits = qnode(Xt[idx], w)
            loss = lossf(logits, yt[idx])
            loss.backward()
            opt.step()
        ep_times.append(time.perf_counter() - t_ep)

    results[name] = {
        "circuit_build_wall_sec": round(build_wall, 3),
        "epoch_secs": [round(t, 3) for t in ep_times],
        "mean_sec_per_epoch": round(float(np.mean(ep_times)), 3),
        "n_samples": len(Xfeat),
        "n_qubits": n_qubits,
        "batch": batch,
    }
    print(f"{name}: {results[name]}", flush=True)


# 1. 4q angle: first 4 features
def circuit_angle_4q(x, w):
    qml.AngleEmbedding(features=x, wires=range(4), rotation="Y")
    qml.StronglyEntanglingLayers(weights=w, wires=range(4))

train_vqc("4q_angle_L2", circuit_angle_4q, 4, X_train[:, :4], epochs=3)

# 2. 6q dense: RY feats 0-5 -> q0-5, RZ feats 6-10 -> q0-4
def dense_build(x, w):
    for q in range(6):
        qml.RY(x[:, q], wires=q)
    for k, q in enumerate(range(5)):
        qml.RZ(x[:, 6 + k], wires=q)
    qml.StronglyEntanglingLayers(weights=w, wires=range(6))

train_vqc("6q_dense_L2", dense_build, 6, X_train, epochs=3)

# 3. 8q angle on MI top-8
def circuit_angle_8q(x, w):
    qml.AngleEmbedding(features=x, wires=range(8), rotation="Y")
    qml.StronglyEntanglingLayers(weights=w, wires=range(8))

train_vqc("8q_angle_top8_L2", circuit_angle_8q, 8, X_train[:, top8], epochs=3)

# 4. 4q amplitude on 11 features padded to 16
def amp_build(x, w):
    qml.AmplitudeEmbedding(features=x, wires=range(4), pad_with=0.0, normalize=True)
    qml.StronglyEntanglingLayers(weights=w, wires=range(4))

train_vqc("4q_amplitude_L2", amp_build, 4, X_train_amp, epochs=3)


# --- Classical timing ---
cls = {}

t0 = time.perf_counter()
LogReg = LogisticRegression(max_iter=1000).fit(X_train, y_train)
t_lr = time.perf_counter() - t0
cls["logreg_fit_sec"] = round(t_lr, 3)

t0 = time.perf_counter()
rf = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(X_train, y_train)
t_rf = time.perf_counter() - t0
cls["rf100_fit_sec"] = round(t_rf, 3)

t0 = time.perf_counter()
svc = SVC(probability=False).fit(X_train, y_train)
t_svc = time.perf_counter() - t0
cls["svc_fit_sec"] = round(t_svc, 3)

t0 = time.perf_counter()
svc.predict(X_val)
t_svc_pred_val = time.perf_counter() - t0
cls["svc_predict_300val_sec"] = round(t_svc_pred_val, 3)

print("Classical:", cls, flush=True)


# --- Runtime projection ---
print("\n=== RUNTIME PROJECTION ===")

# Quantum configs (10 total per plan)
quantum_configs = [
    ("8q_angle_L2", "8q_angle_L3"),
    ("6q_dense_L2", "6q_dense_L3"),
    ("4q_amplitude_L2", "4q_amplitude_L3", "4q_amplitude_L4"),
    ("4q_reup_R2", "4q_reup_R3", "4q_reup_R4"),
]
# Flatten
q_configs = [c for group in quantum_configs for c in group]
print(f"Quantum configs: {len(q_configs)}")
print(f"  {q_configs}")

# Seeds
n_seeds = 3
max_epochs = 60
# Early stopping: assume ~50% of max epochs on average
avg_epochs = 30

# Measured mean sec/epoch (from 3-epoch runs)
measured = {
    "4q_angle_L2": results["4q_angle_L2"]["mean_sec_per_epoch"],
    "6q_dense_L2": results["6q_dense_L2"]["mean_sec_per_epoch"],
    "8q_angle_top8_L2": results["8q_angle_top8_L2"]["mean_sec_per_epoch"],
    "4q_amplitude_L2": results["4q_amplitude_L2"]["mean_sec_per_epoch"],
}
print(f"Measured sec/epoch: {measured}")

# Extrapolate for unmeasured configs (assume similar scaling)
# 8q_L3 ~ 1.5x 8q_L2; 6q_L3 ~ 1.5x 6q_L2; amp_L3 ~ 1.5x amp_L2; amp_L4 ~ 2x amp_L2
# reup: similar to angle per block, but R blocks each have encoding + entangling
extrapolated = {
    "8q_angle_L2": measured["8q_angle_top8_L2"],
    "8q_angle_L3": measured["8q_angle_top8_L2"] * 1.5,
    "6q_dense_L2": measured["6q_dense_L2"],
    "6q_dense_L3": measured["6q_dense_L2"] * 1.5,
    "4q_amplitude_L2": measured["4q_amplitude_L2"],
    "4q_amplitude_L3": measured["4q_amplitude_L2"] * 1.5,
    "4q_amplitude_L4": measured["4q_amplitude_L2"] * 2.0,
    "4q_reup_R2": measured["4q_angle_L2"] * 2.0,  # 2 blocks ~ 2x encoding + entangling
    "4q_reup_R3": measured["4q_angle_L2"] * 3.0,
    "4q_reup_R4": measured["4q_angle_L2"] * 4.0,
}

total_q_sec = 0
for cfg in q_configs:
    sec_per_epoch = extrapolated.get(cfg, measured["4q_angle_L2"])
    cfg_time = sec_per_epoch * avg_epochs * n_seeds
    total_q_sec += cfg_time
    print(f"  {cfg}: ~{sec_per_epoch:.2f}s/epoch * {avg_epochs} ep * {n_seeds} seeds = {cfg_time/3600:.2f}h")

# Classical
classical_models = ["LogReg", "RF100", "RBF_SVC", "ParamMatchedMLP"]
n_classical_configs = 4
# Estimate classical fit times (LogReg + RF + SVC + MLP) * 3 seeds
cls_fit_time = cls["logreg_fit_sec"] + cls["rf100_fit_sec"] + cls["svc_fit_sec"]
# MLP similar to small NN, estimate ~2x LogReg
cls_fit_time += cls["logreg_fit_sec"] * 2
total_c_sec = cls_fit_time * n_seeds
print(f"\nClassical total: ~{total_c_sec/3600:.2f}h")

total_hours = (total_q_sec + total_c_sec) / 3600
print(f"\n=== TOTAL PROJECTED ===")
print(f"  Quantum: {total_q_sec/3600:.2f} hours (1 worker)")
print(f"  Classical: {total_c_sec/3600:.2f} hours (1 worker)")
print(f"  Combined: {total_hours:.2f} hours (1 worker)")
print(f"  With 2 workers parallel: {total_hours/2:.2f} hours")

# Freeze deadline: Fri Nov 27 15:00 Cairo
# Current time: Thu Nov 26 ~23:00 Cairo -> ~16 hours until freeze
print(f"\nTime until freeze (Fri 15:00): ~16 hours")
print(f"1 worker feasible: {'YES' if total_hours < 16 else 'NO (needs 2 workers or config cut)'}")
print(f"2 workers feasible: {'YES' if total_hours/2 < 16 else 'NO'}")


# --- RF 2000 vs 9500 sanity check (SAFE: excludes test rows) ---
print("\n=== RF SANITY CHECK (2000 vs 9500, excl test) ===")
# From the 10000 rows, exclude the 500 test rows -> 9500 available
# The 2000-row benchmark is a subset of the 9500
# Compare RF trained on 2000-row train (1200) vs 9500-row train (9500 - 300 val? No, use all 9500 minus val)
# Actually: the 2000 benchmark is 1200 train + 300 val + 500 test = 2000
# The remaining 8000 rows are unused. So "9500" = 2000 benchmark + 8000 unused - 500 test? Wait.
# The plan says: "compare RF trained on the 2,000-row subset vs on the remaining 9,500 rows"
# But the 2000 includes 500 test. The remaining after excluding test is 9500.
# Safe way: exclude test rows entirely from BOTH.
# Train on: (a) 1200 train from 2000 benchmark; (b) 9500 - 300 val = 9200 train from remaining.
# Evaluate BOTH on SAME validation rows (the 300 val from benchmark).

# Get the 2000 benchmark indices
idx_2k = np.concatenate([data["idx_train"], data["idx_val"], data["idx_test"]])
# Remaining 8000
all_idx = np.arange(10000)
remaining_idx = np.setdiff1d(all_idx, idx_2k)
# Combined 9500 (2000 benchmark - 500 test + 8000 remaining) = 9500
# But we exclude test from both, so train candidates are:
# A: data["idx_train"] (1200)
# B: np.concatenate([data["idx_val"], remaining_idx]) (300 + 8000 = 8300)

# Load raw features for this check
import pandas as pd
df = pd.read_csv("data/raw/Data_for_UCI_named.csv")
feat_names = ["tau1", "tau2", "tau3", "tau4", "p2", "p3", "p4", "g1", "g2", "g3", "g4"]
X_full = df[feat_names].values.astype(np.float64)
y_full = (df["stabf"] == "stable").astype(np.int64).values

# Scaler fit on benchmark train only (consistent with pipeline)
sc = StandardScaler().fit(X_full[data["idx_train"]])

# A: 1200 train
X_A = sc.transform(X_full[data["idx_train"]])
y_A = y_full[data["idx_train"]]

# B: 8300 train (val + remaining)
idx_B = np.concatenate([data["idx_val"], remaining_idx])
X_B = sc.transform(X_full[idx_B])
y_B = y_full[idx_B]

# Validation set (same for both): benchmark val
X_val_bench = sc.transform(X_full[data["idx_val"]])
y_val_bench = y_full[data["idx_val"]]

print(f"Train A: {len(X_A)} rows")
print(f"Train B: {len(X_B)} rows")
print(f"Val (shared): {len(X_val_bench)} rows")

rf_A = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1).fit(X_A, y_A)
rf_B = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1).fit(X_B, y_B)

val_acc_A = rf_A.score(X_val_bench, y_val_bench)
val_acc_B = rf_B.score(X_val_bench, y_val_bench)
val_f1_A = f1_score(y_val_bench, rf_A.predict(X_val_bench), average="macro")
val_f1_B = f1_score(y_val_bench, rf_B.predict(X_val_bench), average="macro")

print(f"RF 1200-train: val_acc={val_acc_A:.4f}, val_macro_f1={val_f1_A:.4f}")
print(f"RF 8300-train: val_acc={val_acc_B:.4f}, val_macro_f1={val_f1_B:.4f}")
print(f"Difference (B-A): acc={val_acc_B-val_acc_A:+.4f}, f1={val_f1_B-val_f1_A:+.4f}")


# Save results
output = {
    "quantum": results,
    "classical": cls,
    "measured_sec_per_epoch": measured,
    "extrapolated_sec_per_epoch": extrapolated,
    "projection": {
        "quantum_configs": q_configs,
        "n_seeds": n_seeds,
        "avg_epochs_assumed": avg_epochs,
        "total_quantum_hours": total_q_sec / 3600,
        "total_classical_hours": total_c_sec / 3600,
        "total_hours_1_worker": total_hours,
        "total_hours_2_workers": total_hours / 2,
        "hours_until_freeze": 16,
    },
    "rf_sanity_check": {
        "train_A_rows": int(len(X_A)),
        "train_B_rows": int(len(X_B)),
        "val_rows": int(len(X_val_bench)),
        "val_acc_1200": val_acc_A,
        "val_acc_8300": val_acc_B,
        "val_f1_1200": val_f1_A,
        "val_f1_8300": val_f1_B,
        "diff_acc": val_acc_B - val_acc_A,
        "diff_f1": val_f1_B - val_f1_A,
    },
    "credit": "Adapted from Phase 0 audit pilot_timing.py (branch wafflic/phase0-audit)"
}

with open("scripts/pilot_results.json", "w") as f:
    json.dump(output, f, indent=2)
print("\nSaved scripts/pilot_results.json")
