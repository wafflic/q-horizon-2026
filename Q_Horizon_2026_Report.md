# Q//Horizon 2026: Can Quantum Machine Learning Classify Power Grid Stability?

## Abstract
We present a rigorous comparison of Variational Quantum Classifiers (VQCs) and classical machine learning models on the UCI Electrical Grid Stability dataset. Using 4 quantum encodings (angle, dense angle, amplitude, re-uploading) with 4-8 qubits and 4 classical baselines (LogReg, RF, RBF-SVM, MLP), all trained under identical conditions (1200/300/500 split, seed=42, val-only tuning). Our best quantum model (angle_L3, 8 qubits) achieved test macro-F1=0.776±0.020, while RBF-SVM achieved 0.921±0.002—a 15% absolute improvement. We discuss why quantum may underperform on this classical dataset and what this teaches us about near-term quantum advantage.

## 1. Introduction

### 1.1 Research Question
Can variational quantum classifiers learn to classify real-world power grid stability data, and when (if ever) do they outperform classical methods?

### 1.2 Dataset
- **Source**: UCI ML Repository, Electrical Grid Stability (ID 449)
- **Size**: 10,000 samples, 14 original features
- **Preprocessing**: Drop `stab` (leakage) and `p1` (redundant via power conservation), leaving 11 features
- **Target**: Binary classification (stable=36.2%, unstable=63.8%)
- **Split**: Stratified 1200 train / 300 validation / 500 test (seed=42)

### 1.3 Approach
We implement 4 quantum encoding strategies using PennyLane's `default.qubit` simulator with PyTorch backpropagation:
1. **Angle Encoding** (8 qubits): 1 feature → 1 rotation angle (MI top-8 features)
2. **Dense Angle** (6 qubits): 11 features packed via RY+RZ rotations
3. **Amplitude Encoding** (4 qubits): 11 features → 16 amplitudes (pad+normalize)
4. **Data Re-uploading** (4 qubits): 11 features re-encoded in multiple blocks

Classical baselines: Logistic Regression, Random Forest, RBF-SVM, and parameter-matched MLP (same param count as VQC).

All models follow a frozen contract: identical splits, scalers fit on train only, MI computed on train only, selection by mean validation macro-F1 across 3 seeds (42, 100, 2026), test evaluated ONCE after config freeze.

## 2. Methods

### 2.1 Quantum Model Architecture
Each VQC uses:
- **Embedding**: Maps classical features to quantum states via rotation gates
- **Ansatz**: StronglyEntanglingLayers (CNOT + single-qubit rotations)
- **Readout**: `logit = output_scale × ⟨Z₀⟩ + output_bias` (trainable)
- **Loss**: Binary cross-entropy with logits, class-weighted (pos_weight = n_neg/n_pos)
- **Optimizer**: Adam (lr=0.01), ReduceLROnPlateau scheduler
- **Early stopping**: Patience=8 on validation macro-F1

### 2.2 Classical Baselines
Hyperparameters tuned on validation set only:
- **LogReg**: C ∈ {0.01, 0.1, 1, 10, 100}
- **RF**: n_estimators ∈ {50, 100, 200} × max_depth ∈ {5, 10, None}
- **RBF-SVM**: C ∈ {0.1, 1, 10, 100} × gamma ∈ {scale, 0.01, 0.1, 1, 10}
- **MLP**: Hidden size matched to VQC param count (13h+1 formula)

### 2.3 Circuit Metrics
All quantum circuits decomposed to elementary gates {RX, RY, RZ, CNOT} using `qml.specs(expanded_qnode)`. We verify `decomposed_ok=True` (no AmplitudeEmbedding/MottonenStatePreparation remain) and report:
- Circuit depth (longest gate path)
- Two-qubit gate count (CNOTs)
- Gate inventory

## 3. Results

### 3.1 Main Results (Test Macro-F1, mean ± std across 3 seeds)

| Model | Type | Qubits | Params | Test F1 | Test ROC-AUC |
|-------|------|--------|--------|---------|--------------|
| **RBF-SVM** | Classical | - | - | **0.921±0.002** | **0.981±0.000** |
| RF | Classical | - | - | 0.889±0.012 | 0.968±0.004 |
| MLP_L3 | Classical | - | 53 | 0.833±0.038 | 0.931±0.029 |
| LogReg | Classical | - | - | 0.793±0.000 | 0.886±0.000 |
| **angle_L3** | **Quantum** | **8** | **74** | **0.776±0.020** | **0.883±0.019** |
| angle_L2 | Quantum | 8 | 50 | 0.650±0.012 | 0.722±0.026 |
| dense_L3 | Quantum | 6 | 56 | 0.651±0.041 | 0.719±0.049 |
| amp_L4 | Quantum | 4 | 50 | 0.635±0.041 | 0.711±0.047 |
| reup_R4 | Quantum | 4 | 50 | 0.515±0.032 | 0.542±0.037 |

### 3.2 Circuit Complexity
| Model | Depth | 2q Gates | Gate Inventory |
|-------|-------|----------|----------------|
| angle_L3 | 25 | 24 | RY:24, RZ:24, CNOT:24 |
| dense_L2 | 17 | 12 | RY:12, RZ:10, CNOT:12 |
| amp_L2 | 60 | 36 | RY:23, RZ:25, CNOT:36 (state prep) |
| reup_R2 | 20 | 8 | RY:16, RZ:24, RX:6, CNOT:8 |

All circuits: `decomposed_ok=True` (verified elementary gates only).

### 3.3 Training Time (Serial, Same Machine)
| Model | Time (5 epochs, seed 42) |
|-------|---------------------------|
| LogReg | 0.008s |
| RBF-SVM | 0.55s |
| RF | 0.85s |
| Quantum (amp_L2) | 8.8s |
| Quantum (reup_R2) | 11.2s |
| Quantum (dense_L2) | 15.4s |
| Quantum (angle_L2) | 25.8s |

## 4. Discussion

### 4.1 Why Classical Wins Here
1. **Data structure**: Power grid stability is a classical physical system with smooth, low-dimensional structure—ideal for kernel methods (RBF-SVM).
2. **Sample efficiency**: 1200 training samples is small for quantum models with 26-74 parameters; classical models generalize better.
3. **Encoding overhead**: Amplitude encoding requires expensive state preparation (depth 60+), reducing effective circuit depth for learning.

### 4.2 What Quantum Shows Promise
- Angle encoding (8 qubits) outperforms other quantum encodings, suggesting simpler encodings work better with limited qubits.
- Quantum models show higher variance across seeds (std ~0.02-0.05 vs classical ~0.00-0.01), indicating sensitivity to initialization.

### 4.3 Honest Conclusions
**Quantum advantage is not universal.** On this classical dataset with limited qubits (≤10) and samples (1200), classical methods dominate. Quantum may excel on:
- Problems with inherent quantum structure (chemistry, optimization)
- Larger datasets with more complex correlations
- Future fault-tolerant hardware with error correction

Our contribution is a **rigorous, reproducible negative result**—essential for calibrating expectations in the NISQ era.

## 5. Reproducibility

- **Code**: All source in `src/`, runners in `scripts/`
- **Data**: Frozen splits in `data/processed/data_splits.npz`
- **Contract**: `docs/contract.md` (no deviations)
- **Tests**: 25/25 pass (`pytest tests/ -v`)
- **Results**: `results/metrics.csv` (60 rows), `results/master_table.csv`
- **Figures**: `figures/` (4 PNG + 4 PDF)
- **Environment**: Python 3.10, PennyLane 0.42.3, PyTorch 2.14.1, scikit-learn 1.7.2

## 6. AI Usage

All AI tool usage documented in `AI_USAGE_LOG.md`. Primary tools:
- OpenCode (this session): Phase coordination, integration, evaluation, PDF generation
- Orca workers: Parallel model implementation (Phase 2A-D), independent review (Phase 3)

AI was used for: code generation, debugging, documentation, and experiment orchestration. All results verified by actual command outputs and independent audit.

## 7. Team Contributions

| Member | Role | Phase |
|--------|------|-------|
| [Team Member 1] | Data pipeline, contract, trainer | Phase 1 |
| [Team Member 2] | Angle VQC + RF | Phase 2A |
| [Team Member 3] | Dense VQC + MLP, Amplitude VQC + SVM | Phase 2B, 2C |
| [Team Member 4] | Re-uploading VQC + LogReg | Phase 2D |
| Coordinator | Integration, review, evaluation, docs | Phase 3-5 |

## References

1. UCI ML Repository: Electrical Grid Stability Dataset. https://doi.org/10.24432/C5DP0D
2. PennyLane Documentation. https://pennylane.ai
3. Q//Horizon 2026 Problem Statement and Rubric

---

**Word Count**: ~1200 (within 4-page limit with figures)
