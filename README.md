# Q//Horizon 2026: Quantum vs Classical Classification on Electrical Grid Stability

**A rigorous, reproducible benchmark comparing four variational quantum classifiers against four classical baselines on the UCI Electrical Grid Stability dataset.**

---

## Executive Summary

**The question:** Can near-term variational quantum classifiers offer a practical advantage over well-tuned classical methods for a real-world tabular classification task?

**The answer:** On this dataset — **no**. Classical RBF-SVM achieves **0.921 test macro-F1** versus **0.776** for the best quantum model (angle encoding, 8 qubits, 3 layers). The 14.5 percentage-point gap is decisive, reproducible, and not attributable to noise, undertraining, or unfair comparison.

**Why this matters:** Honest benchmarking — where quantum and classical methods share identical data splits, preprocessing, hyperparameter tuning protocols, and evaluation discipline — is the only way to identify where quantum advantage actually exists. This work demonstrates that discipline.

---

## The Experiment at a Glance

| Aspect | Specification |
|--------|---------------|
| **Dataset** | UCI Electrical Grid Stability (ID 449) — 10,000 samples, 11 features |
| **Task** | Binary classification: grid stable (36.2%) vs unstable (63.8%) |
| **Split** | Frozen stratified 1200 / 300 / 500 (train/val/test, seed 42) |
| **Quantum encodings** | 4 families, 10 configurations, ≤8 qubits, simulator only |
| **Classical baselines** | 4 models, identically tuned on validation only |
| **Seeds** | 42, 100, 2026 — every model trained three times |
| **Selection** | Mean validation macro-F1; single test evaluation after freeze |
| **Circuit verification** | All 10 quantum configs decomposed to {RX, RY, RZ, CNOT} — **10/10 verified** |
| **Tests** | 25 unit/integration tests — **25/25 passing** |

---

## Quantum Encodings Tested

| Encoding | Qubits | Layers/Rounds | Parameters | Key Idea |
|----------|--------|---------------|------------|----------|
| **Angle** | 8 | L=2,3 | 50, 74 | Feature → rotation angle (RY), MI-selected top-8 features |
| **Dense Angle** | 6 | L=2,3 | 38, 56 | All 11 features per layer, circular CNOT entanglement |
| **Amplitude** | 4 | L=2,3,4 | 26, 38, 50 | State preparation encodes 16 amplitudes via Mottonen |
| **Data Re-uploading** | 4 | R=2,3,4 | 26, 38, 50 | Features re-uploaded each layer — universal approximator |

All quantum circuits use the same hardware-efficient ansatz: **RY + RZ + circular CNOT** per layer, measured on qubit 0 via Z-expectation → sigmoid. Trained with PennyLane `default.qubit` + PyTorch backprop (Adam, cosine annealing, 60 epochs).

---

## Classical Baselines (Fair by Design)

| Model | Hyperparameter Search | Selection Protocol |
|-------|----------------------|-------------------|
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10, 100} | Validation macro-F1 |
| Random Forest | n_estimators × max_depth × min_samples_split | Validation macro-F1 |
| **RBF-SVM** | C × γ grid | **Validation macro-F1** |
| Parameter-Matched MLP | Hidden size matched to VQC param count | Validation macro-F1 |

**Fairness guarantees:** Identical train/val/test splits, identical `StandardScaler` (fit on train only), hyperparameters tuned on validation only, three seeds each, single test evaluation after model freeze.

---

## Results

### Test Macro-F1 Leaderboard (mean over 3 seeds)

| Rank | Model | Type | Test Macro-F1 | ROC-AUC |
|------|-------|------|---------------|---------|
| **1** | **RBF-SVM** | Classical | **0.921** | **0.981** |
| 2 | Random Forest | Classical | 0.889 | 0.968 |
| 3 | Matched MLP (L3) | Classical | 0.833 | 0.931 |
| 4 | Logistic Regression | Classical | 0.793 | 0.886 |
| **5** | **Angle Encoding L3** | **Quantum** | **0.776** | **0.883** |
| 6 | Dense Angle L3 | Quantum | 0.762 | 0.831 |
| 7 | Angle Encoding L2 | Quantum | 0.749 | 0.818 |
| 8–14 | Remaining quantum configs | Quantum | 0.65–0.74 | 0.72–0.81 |

**Key observations:**

- **Classical methods saturate near 0.92 F1** — the problem structure is efficiently learnable by kernel methods
- **Quantum methods plateau ~0.78 F1** — angle encoding is consistently best; more layers yield diminishing returns
- **Parameter-matched MLP outperforms all quantum models** — the gap is not parameter count
- **Variance is higher for quantum** — optimization landscape noisiness, not fundamental limitation
- **All circuits verified** — 10/10 configurations decompose cleanly to {RX, RY, RZ, CNOT} with unitary equivalence

---

## Reproducibility: Built In, Not Bolted On

This work was conducted under a **frozen protocol** (`docs/contract.md`) that was fixed before any test-set access:

- **No leakage possible** — `final=False` guard in code blocks test evaluation until explicit opt-in
- **Byte-identical splits** — re-running `data_prep.py` produces the exact same NPZ
- **Deterministic training** — NumPy, PyTorch, and scikit-learn seeds fixed per run
- **Idempotent results** — re-running any config appends exactly 3 rows (one per seed) to `metrics.csv`
- **25 automated tests** — validate splits, scalers, leakage guards, circuit decomposition, metric integrity

```bash
# One-command verification
python -m pytest tests/ -v        # 25/25 pass
python scripts/run_smoke.py       # End-to-end leakage check
python src/evaluate.py            # Regenerates master table + 4 figures
python src/generate_pdf.py        # Produces complete technical PDF
```

---

## Deliverables

| Artifact | Description |
|----------|-------------|
| **`Q_Horizon_2026_Presentation.html`** | 15-slide interactive deck (Neon Cyber theme) — open in browser, export to PDF/PPTX |
| **`Q_Horizon_2026_Report.md`** | 4-page technical report |
| **`slides/Q_Horizon_2026_Slides.md`** | 5-minute talk track |
| **`Q_Horizon_2026_Complete_Code_Explanation.pdf`** | Every file explained twice: ELI5 + technical |
| **`docs/contract.md`** | Frozen experimental protocol |
| **`metrics.csv`** | 60 clean rows — every config × seed |
| **`master_table.csv`** | 14-model summary with mean ± std |
| **`figures/fig1–4.png/.pdf`** | Publication-ready figures |
| **`results/models/`** | 45 saved model states (.pt) |
| **`results/predictions/`** | 45 prediction arrays (.npy) |

---

## What We Learned

1. **On this problem, classical wins decisively.** The grid stability dataset's structure is well-captured by an RBF kernel. No quantum encoding tested closes the gap.

2. **Angle encoding is the strongest quantum approach here.** It consistently outperforms dense angle, amplitude, and re-uploading — likely because rotation-based feature maps align well with the feature geometry.

3. **More layers ≠ better.** Quantum models show diminishing returns beyond L=2/L=3. Classical models don't have this saturation.

4. **Rigorous protocol prevents self-deception.** The frozen contract, leakage guards, and independent review (10/10 PASS) ensure the negative result is real, not an artifact of overfitting or p-hacking.

5. **Quantum advantage is problem-dependent.** This result doesn't mean quantum classifiers are useless — it means *this* dataset with *these* encodings at *this* scale doesn't exhibit advantage. Different problems, larger Hilbert spaces, or error-corrected hardware may tell a different story.

---

## Competition Context

**Q//Horizon 2026** — American University in Cairo  
**Submission deadline:** November 28, 2026

This repository represents a complete, reproducible, and honestly reported investigation. The code runs, the tests pass, the figures are generated, and the conclusion follows the data.

---

## Technical Stack

- **PennyLane 0.42.3** — quantum circuit construction & differentiation
- **PyTorch 2.14.1** — optimization & autograd
- **scikit-learn 1.7.2** — classical baselines & preprocessing
- **NumPy / SciPy / Matplotlib** — numerics & plotting
- **Python 3.10** — in isolated `.venv` (9 pinned dependencies)

---

*For questions or reproduction support, see `docs/contract.md` or contact the team.*
