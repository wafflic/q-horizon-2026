# Frozen Training Contract — Q//Horizon 2026 Phase 1

**This document is the single source of truth for all Phase 2 model workers.**
Every number, policy, and convention below is FIXED. Do not change without coordinator approval.

---

## 1. Data Protocol

### 1.1 Raw Data
- Source: UCI Electrical Grid Stability (ID 449), `Data_for_UCI_named.csv`
- SHA256: `7afc3154fed9cd65258b3403b60381fe6b0d832bf817a1ea4866395d05a84a83`
- 10,000 rows, 14 columns

### 1.2 Preprocessing (src/data_prep.py — FROZEN)
1. **Drop `stab`**: Target leakage — `stabf` is defined by `sign(stab)`.
2. **Drop `p1`**: Redundant — power conservation gives `p1 = -(p2 + p3 + p4)` to `~6.2e-15`.
3. **Encode `stabf`**: `stable = 1`, `unstable = 0`.
4. **Remaining 11 features** (fixed order): `tau1, tau2, tau3, tau4, p2, p3, p4, g1, g2, g3, g4`.

### 1.3 Frozen Stratified Split
- **2,000-row benchmark subset** selected from 10,000 rows (stratified, seed=42).
- Split: **1,200 train / 300 val / 500 test**.
- Split seed: **42** (StratifiedShuffleSplit at each stage).
- Saved to: `data/processed/data_splits.npz` with arrays:
  - `idx_train`, `idx_val`, `idx_test` — indices into original 10,000-row order
  - `X_raw` (10000, 11), `y_raw` (10000,)
  - `X_train_std`, `X_val_std`, `X_test_std` — StandardScaler transformed
  - `X_train_amp`, `X_val_amp`, `X_test_amp` — MinMaxScaler(0, π) transformed
  - `y_train`, `y_val`, `y_test`
  - `feature_names`, `split_seed=42`, `mi_seed=42`

### 1.4 Scalers (fit on TRAIN only)
- **StandardScaler**: z-score. OOR values transformed using train mean/std (no clipping).
- **MinMaxScaler(feature_range=(0, π))**: Linear map from train min/max to [0, π]. OOR values extrapolate beyond bounds.
- Saved: `data/processed/scalers.pkl` (both scalers + train min/max per feature).

### 1.5 Mutual Information Feature Ranking
- Computed on **TRAIN only** (1200 rows), `random_state=42`.
- Top-8 indices saved to `data/processed/top8_features.json`.
- Used by 8-qubit Angle Encoding (1-to-1 on top-8 features).

---

## 2. Model Training Contract (src/vqc_trainer.py)

### 2.1 Quantum Trainer (VQCTrainer)
Every quantum model reuses this class. Key fixed hyperparameters:

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Device | `default.qubit` | Simulator only |
| Diff method | `backprop` | 10-30x faster than parameter-shift |
| Optimizer | Adam | Standard, stable |
| Loss | `BCEWithLogitsLoss` | Logits + BCE, numerically stable |
| Class weight | `pos_weight = n_neg / n_pos` (train) | Handles 63.8%/36.2% imbalance |
| Readout | `output_scale * <Z0> + output_bias` | Trainable scale + bias |
| Decision threshold | 0.5 | Fixed |
| Batch size | 32 | Fits in memory, stable gradients |
| Max epochs | 60 | With early stopping |
| Early stopping | Mean val macro-F1, patience=8 | Prevents overfitting |
| Learning rate | 0.01 | Standard for Adam |
| LR schedule | Halve on plateau (patience=4, min_lr=1e-4) | Adaptive |
| Seeds | [42, 100, 2026] | Fixed, reported as mean ± std |
| Wall-time | Measured per run | Reported in CSV |

### 2.2 Leakage Guard
- **Test evaluation ONLY when caller passes `final=True`**.
- Default `final=False` — validation-only.
- A stray call without `final=True` MUST NOT touch test rows.

### 2.3 Model Name Scheme (UNIQUE per configuration)
- Format: `{encoding}_{variant}`
  - `angle_L2`, `angle_L3` — 8-qubit Angle Encoding, 2/3 layers
  - `dense_L2`, `dense_L3` — 6-qubit Dense Angle, 2/3 layers
  - `amp_L2`, `amp_L3`, `amp_L4` — 4-qubit Amplitude, 2/3/4 layers
  - `reup_R2`, `reup_R3`, `reup_R4` — 4-qubit Data Re-uploading, 2/3/4 blocks
- Enforced in code: duplicate `model_name` raises `ValueError`.

### 2.4 Metrics CSV (EXACT columns, exact order)
```
model_name, model_type, encoding, qubits, num_features, layers,
trainable_params, circuit_depth, two_qubit_gates, train_time_sec,
seed, val_f1, test_acc, test_f1, test_roc_auc
```
- For classical: `qubits=0`, `circuit_depth=0`, `two_qubit_gates=0`, `layers=0`.
- `trainable_params` = ALL trainable tensors (circuit + output scale + bias).
- `test_*` columns empty (`""`) when `final=False`.
- Saved to: `results/metrics.csv` (appended across all runs).

### 2.5 Predictions
- Test probabilities saved to: `results/predictions/{model_name}_seed{seed}.npy`
- Only when `final=True`.
- Shape: (n_test,) — probability of positive class (stable=1).

### 2.6 ROC-AUC Convention
- **Positive class = stable = 1**.
- Scores = predicted probability of class 1 (or logits converted via sigmoid).
- Helper `_roc_auc_score(y_true, y_score)` used everywhere.

### 2.7 Classical Baseline Runner
- `run_classical_baseline()` — same CSV/prediction contract.
- Classical models: Logistic Regression, Random Forest, RBF-SVM, Parameter-Matched MLP.
- Hyperparameter tuning on **validation only** (grid search / random search).

---

## 3. Circuit Metrics (src/circuit_metrics.py)

### 3.1 Gate Set
**Elementary gates: `{RX, RY, RZ, CNOT}`**
- All circuits decomposed to this set.

### 3.2 Connectivity Assumption
**All-to-all on simulator** — no SWAP overhead. `default.qubit` has no topology constraints.

### 3.3 Decomposition Rules
- `AngleEmbedding(rotation="Y")` → `RY` on each qubit
- `AngleEmbedding(rotation="X")` → `RX` on each qubit
- `AngleEmbedding(rotation="Z")` → `RZ` on each qubit
- Dense Angle (manual `RY`/`RZ`) → already elementary
- `AmplitudeEmbedding` → Expanded via `qml.transforms.decompose` (Mottonen-style state prep)
- `StronglyEntanglingLayers` → Already CNOT + single-qubit rotations
- Data Re-uploading blocks → Manual `RY`/`RZ`/`CNOT` sequences

### 3.4 Verification
- `decomposed_ok` flag returned: `True` iff no unexpanded embedding/state-prep ops remain.
- `verify_decomposition(metrics)` raises `AssertionError` if `decomposed_ok=False`.
- Metrics reported: `depth`, `two_qubit_gates`, `gate_inventory`.

---

## 4. Tuning Budget Policy

### 4.1 Validation-Based Selection
- **Selection metric: Mean validation macro-F1 across 3 seeds**.
- Each model worker gets an **equal, documented budget of validation-based trials**.
- Budget per quantum model: **2 configurations (L=2,3 or R=2,3,4) × 3 seeds = 6 runs**.
- Budget per classical model: **Validation grid search (documented per model) × 3 seeds**.
- **No test evaluation during tuning**. Test evaluated ONCE after all configs frozen.

### 4.2 Freeze Rule
- Experiment freeze: **Fri Nov 27, 15:00 Cairo**.
- After freeze: no hyperparameter changes, no new configs.
- Phase 2 final runs: test evaluation with `final=True` on frozen configs.

---

## 5. Environment & Reproducibility

### 5.1 Shared Venv
- Path: `C:\Users\ZOZINHO\Downloads\university\Q horizon\.venv` (Python 3.10)
- **Activate from any worktree**:
  ```powershell
  & "C:\Users\ZOZINHO\Downloads\university\Q horizon\.venv\Scripts\Activate.ps1"
  ```
- Or in bash: `source /c/Users/ZOZINHO/Downloads/university/Q\ horizon/.venv/Scripts/activate`

### 5.2 Pinned Requirements
- See `requirements.txt` (generated by `pip freeze` in this worktree).

### 5.3 Running the Pipeline
```powershell
# 1. Activate venv
& "C:\Users\ZOZINHO\Downloads\university\Q horizon\.venv\Scripts\Activate.ps1"

# 2. Generate frozen data (already done in Phase 1)
python src/data_prep.py

# 3. Run model (example)
python src/person1_models.py  # or other model scripts

# 4. Smoke test
python scripts/run_smoke.py

# 5. Run tests
pytest tests/ -v
```

---

## 6. Version & Freeze Info

- **Contract version**: 1.0 (Phase 1 deliverable)
- **Frozen**: Thu Nov 26, ~23:00 Cairo (this commit)
- **Experiment freeze**: Fri Nov 27, 15:00 Cairo
- **Coordinator integrates**: This worktree → main after review.

---

**ALL LATER WORKERS MUST READ AND FOLLOW THIS CONTRACT.**
Any deviation must be approved by the coordinator and documented.
