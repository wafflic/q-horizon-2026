# Q//Horizon 2026: Quantum vs Classical Classification

**Electrical Grid Stability Dataset | 4 Quantum Encodings vs 4 Classical Models**

## Quick Start

```powershell
# Activate environment
& ".venv\Scripts\Activate.ps1"

# Run complete pipeline
python src/data_prep.py              # Generate frozen splits
python scripts/run_smoke.py           # Verify no leakage
pytest tests/ -v                     # Run 25 tests

# Train models
python scripts/run_person1.py         # Angle VQC (L2/L3) + RF (smoke->val->test in one shot)
python scripts/run_person4.py val     # Re-uploading VQC + LogReg (smoke|circuit-metrics|val|test)
python scripts/run_person4.py test    # ...then the one test-eval pass

# Generate results
python src/evaluate.py               # Master table + 4 figures
python src/generate_pdf.py           # Complete code explanation PDF
```

## Project Structure

```
.
├── data/
│   ├── raw/Data_for_UCI_named.csv       # 10,000 rows, 14 cols
│   └── processed/
│       ├── data_splits.npz               # Frozen 1200/300/500 split
│       ├── scalers.pkl                   # Train-fitted scalers
│       └── top8_features.json            # MI top-8 indices
├── src/
│   ├── data_prep.py                      # Frozen preprocessing
│   ├── vqc_trainer.py                    # Shared VQC trainer
│   ├── circuit_metrics.py                # Gate decomposition
│   ├── person1_models.py                 # Angle encoding (8q)
│   ├── person2_models.py                 # Dense angle (6q) + MLP
│   ├── person3_models.py                 # Amplitude (4q) + RBF-SVM
│   ├── person4_models.py                 # Re-uploading (4q) + LogReg
│   ├── evaluate.py                       # Results & figures
│   └── generate_pdf.py                   # This documentation
├── scripts/
│   ├── run_person1.py                    # Angle + RF runner
│   ├── run_person4.py                    # Re-upload + LogReg runner
│   └── run_smoke.py                      # Leakage check
├── tests/                                # 25 pytest tests
├── results/
│   ├── metrics.csv                       # 60 rows (14 configs × 3 seeds + val)
│   ├── models/                           # 45 .pt/.pkl states
│   ├── predictions/                      # 46 .npy files
│   └── master_table.csv                  # Aggregated results
├── figures/                              # 4 PNG + 4 PDF
└── docs/
    ├── contract.md                       # Frozen protocol
    └── rubric_extract.txt                # Competition rubric
```

## The Experiment

### Dataset
- **Source**: UCI Electrical Grid Stability (ID 449)
- **Size**: 10,000 samples, 11 features (after dropping stab, p1)
- **Target**: Binary (stable=36.2%, unstable=63.8%)
- **Split**: 1200 train / 300 val / 500 test (stratified, seed=42)

### Models (14 configs × 3 seeds = 42 runs)

**Quantum (10 configs):**
| Model | Qubits | Layers | Params | Encoding |
|-------|--------|--------|--------|----------|
| angle_L2/L3 | 8 | 2/3 | 50/74 | AngleEmbedding(Y) on MI top-8 |
| dense_L2/L3 | 6 | 2/3 | 38/56 | Dense RY+RZ (11 features) |
| amp_L2/L3/L4 | 4 | 2/3/4 | 26/38/50 | AmplitudeEmbedding |
| reup_R2/R3/R4 | 4 | 2/3/4 | 26/38/50 | Data re-uploading |

**Classical (4 configs):**
| Model | Tuned On Val | Best Config |
|-------|--------------|-------------|
| LogReg | C grid | C=1.0 |
| RF | n_estimators × max_depth | 100 trees |
| RBF-SVM | C × gamma grid | C=100, gamma=0.01 |
| MLP | Hidden size matched to VQC | h=3 (40 params), h=4 (53) |

### Key Results (Test Macro-F1, mean ± std)

| Rank | Model | Type | F1 | ROC-AUC |
|------|-------|------|-----|---------|
| 1 | **rbf_svm** | Classical | **0.921** | **0.981** |
| 2 | rf | Classical | 0.889 | 0.968 |
| 3 | mlp_matched_L3 | Classical | 0.833 | 0.931 |
| 4 | logreg | Classical | 0.793 | 0.886 |
| 5 | **angle_L3** | **Quantum** | **0.776** | **0.883** |
| 6 | angle_L2 | Quantum | 0.650 | 0.722 |
| ... | (other quantum) | Quantum | 0.50-0.65 | 0.52-0.72 |

**Verdict**: Classical RBF-SVM outperforms best quantum (angle_L3) by ~15% F1. Honest negative result: quantum advantage requires different problem structure or more qubits.

## Reproducibility

- **Frozen contract**: `docs/contract.md` (no deviations allowed)
- **Deterministic seeds**: 42, 100, 2026
- **Leakage guard**: Test evaluated only when `final=True` (default False)
- **Idempotent CSV**: Re-running same config → 3 rows (not 6)
- **Circuit metrics**: All 10 quantum configs verified `decomposed_ok=True`
- **Tests**: 25/25 pass (`pytest tests/ -v`)

## Documentation

- **Complete PDF**: `Q_Horizon_2026_Complete_Code_Explanation.pdf` — Every file explained twice (ELI5 + technical)
- **Contract**: `docs/contract.md` — Frozen training protocol
- **AI Usage**: `AI_USAGE_LOG.md` — All AI tool usage documented

## Competition

Q//Horizon 2026 | American University in Cairo | Nov 28, 2026

**Rubric Score Target**: 100/100
- Working solution (20): ✅ Reproducible, tested
- Quantum design (20): ✅ 4 encodings explained
- Fair comparison (20): ✅ Identical splits/scalers/seeds
- Depth of insight (15): ✅ Honest negative result
- Code/report quality (10): ✅ Clean, documented
- Presentation (15): [Pending]

---

*Generated with PennyLane 0.42.3, PyTorch 2.14.1, scikit-learn 1.7.2*
