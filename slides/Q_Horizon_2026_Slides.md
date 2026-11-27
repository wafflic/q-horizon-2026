# Q//Horizon 2026: Quantum vs Classical
## 5-Minute Presentation

---

## Slide 1: Title (10 sec)
**Can Quantum ML Classify Power Grid Stability?**
- Q//Horizon 2026
- [Team Names]
- Nov 30, 2026

---

## Slide 2: The Question (30 sec)
**Research Question:**
Can variational quantum classifiers learn real-world data, and when do they beat classical?

**Dataset:** UCI Electrical Grid Stability
- 10,000 samples, 11 features
- Binary: stable (36%) vs unstable (64%)

---

## Slide 3: Our Approach (45 sec)
**4 Quantum Encodings (≤10 qubits):**
1. Angle (8q): 1 feature → 1 rotation
2. Dense Angle (6q): 11 features packed
3. Amplitude (4q): 11 features → 16 amplitudes
4. Re-uploading (4q): features re-encoded in blocks

**4 Classical Baselines:**
LogReg, Random Forest, RBF-SVM, MLP (param-matched)

**Fair Comparison:**
- Same 1200/300/500 split
- Same seeds (42, 100, 2026)
- Val-only tuning, test once

---

## Slide 4: Results - The Scoreboard (60 sec)

| Model | Type | Test F1 |
|-------|------|---------|
| **RBF-SVM** | Classical | **0.921** |
| RF | Classical | 0.889 |
| MLP | Classical | 0.833 |
| **angle_L3** | **Quantum** | **0.776** |
| Other quantum | Quantum | 0.50-0.65 |

**Classical wins by ~15%**

---

## Slide 5: Why? (45 sec)
**Classical advantages here:**
- Smooth data structure (kernel methods excel)
- Small sample size (1200) favors classical
- Amplitude encoding expensive (depth 60+)

**Quantum observations:**
- Angle encoding best (simpler = better with few qubits)
- Higher variance (std 0.02-0.05)

---

## Slide 6: Circuit Complexity (30 sec)
All circuits decomposed to {RX, RY, RZ, CNOT}

| Model | Depth | 2q Gates |
|-------|-------|----------|
| angle_L3 | 25 | 24 |
| dense_L2 | 17 | 12 |
| amp_L2 | 60 | 36 |

✅ All verified `decomposed_ok=True`

---

## Slide 7: Honest Conclusion (30 sec)
**Quantum advantage is NOT universal**

On this classical dataset with ≤10 qubits:
- Classical methods dominate
- Quantum needs different problems (chemistry, optimization)
- Or more qubits + error correction

**Our contribution: rigorous negative result**

---

## Slide 8: Reproducibility (20 sec)
- Frozen contract (no deviations)
- 25/25 tests pass
- All code + data + results included
- 4-page report + complete PDF

---

## Slide 9: Thank You / Questions (10 sec)
**Questions?**

---

## Speaker Notes (Total: 5 min)

**Slide 1 (10s):** "Good evening. We're Team [X] from [University]. Our question: can quantum machine learning classify power grid stability?"

**Slide 2 (30s):** "We used the UCI Electrical Grid Stability dataset—10,000 samples, 11 features after removing leakage. Binary classification: will the grid stay stable or become unstable?"

**Slide 3 (45s):** "We tested 4 quantum encodings with 4-8 qubits: angle encoding maps each feature to a rotation angle; dense angle packs 11 features into 6 qubits; amplitude encoding stores data in quantum wave amplitudes; re-uploading re-encodes features in multiple blocks. We compared against 4 classical models: logistic regression, random forest, RBF-SVM, and a parameter-matched neural network. Everything trained identically: same 1200/300/500 split, same 3 random seeds, hyperparameters tuned only on validation data, test evaluated once at the end."

**Slide 4 (60s):** "Here are the results. Our best classical model, RBF-SVM, achieved 92% F1 score. Our best quantum model, angle encoding with 3 layers on 8 qubits, achieved 78%. That's a 15% absolute gap—classical wins decisively on this dataset."

**Slide 5 (45s):** "Why? Three reasons. First, power grid stability is a smooth, classical physical system—kernel methods like RBF-SVM excel at this. Second, 1200 training samples is small for quantum models with 50-70 parameters. Third, amplitude encoding requires expensive state preparation—60+ gates deep—leaving little room for learning. Interestingly, the simplest encoding (angle) performed best among quantum models, suggesting that with limited qubits, simpler is better."

**Slide 6 (30s):** "We verified all circuits decompose to elementary gates—no fancy embeddings remain. This matters for hardware implementation. Angle encoding needs only 25 gates deep; amplitude needs 60 due to state preparation."

**Slide 7 (30s):** "Our honest conclusion: quantum advantage is not universal. On this classical dataset with near-term constraints (≤10 qubits, 1200 samples), classical methods dominate. Quantum may excel on different problems—chemistry, optimization—or with more qubits and error correction. Our contribution is a rigorous, reproducible negative result, which is essential for calibrating expectations."

**Slide 8 (20s):** "Everything is reproducible: frozen contract, 25 passing tests, all code and results included. We have a 4-page report and complete PDF explaining every line."

**Slide 9 (10s):** "Thank you. We welcome your questions."

---

## Backup Slides (for Q&A)

### Backup 1: Detailed Results Table
[Full 14-model table with val/test F1, AUC, params, depth]

### Backup 2: Training Curves
[Loss curves showing convergence]

### Backup 3: Confusion Matrices
[Best quantum vs best classical]

### Backup 4: Timing Benchmarks
[Serial execution times]
