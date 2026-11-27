#!/usr/bin/env python
"""
Generate a comprehensive PDF explaining every aspect of the Q//Horizon 2026 codebase.
Each concept gets an ELI5 explanation and a technical deep-dive.
"""
from pathlib import Path
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT

OUTPUT_PDF = Path("Q_Horizon_2026_Complete_Code_Explanation.pdf")

styles = getSampleStyleSheet()

# Custom styles
title_style = ParagraphStyle(
    'CustomTitle',
    parent=styles['Heading1'],
    fontSize=24,
    textColor=colors.HexColor('#1a237e'),
    spaceAfter=30,
    alignment=TA_CENTER,
)

h1_style = ParagraphStyle(
    'CustomH1',
    parent=styles['Heading1'],
    fontSize=18,
    textColor=colors.HexColor('#283593'),
    spaceAfter=12,
    spaceBefore=20,
)

h2_style = ParagraphStyle(
    'CustomH2',
    parent=styles['Heading2'],
    fontSize=14,
    textColor=colors.HexColor('#3949ab'),
    spaceAfter=8,
    spaceBefore=12,
)

eli5_style = ParagraphStyle(
    'ELI5',
    parent=styles['Normal'],
    fontSize=11,
    textColor=colors.HexColor('#1b5e20'),
    backColor=colors.HexColor('#e8f5e9'),
    borderPadding=8,
    spaceAfter=10,
    leftIndent=10,
)

nerd_style = ParagraphStyle(
    'Nerd',
    parent=styles['Normal'],
    fontSize=10,
    textColor=colors.HexColor('#4a148c'),
    backColor=colors.HexColor('#f3e5f5'),
    borderPadding=8,
    spaceAfter=10,
    leftIndent=10,
)

code_style = ParagraphStyle(
    'Code',
    parent=styles['Code'],
    fontSize=8,
    textColor=colors.black,
    backColor=colors.HexColor('#f5f5f5'),
    borderPadding=6,
    spaceAfter=8,
)


def add_section(story, title, eli5, nerd, code_example=None):
    """Add a section with ELI5 and Nerd explanations."""
    story.append(Paragraph(title, h1_style))
    story.append(Paragraph(f"<b>ELI5:</b> {eli5}", eli5_style))
    story.append(Paragraph(f"<b>Nerd:</b> {nerd}", nerd_style))
    if code_example:
        story.append(Paragraph(f"<b>Code:</b><br/>{code_example}", code_style))
    story.append(Spacer(1, 0.2 * inch))


def build_pdf():
    doc = SimpleDocTemplate(str(OUTPUT_PDF), pagesize=A4,
                            rightMargin=72, leftMargin=72,
                            topMargin=72, bottomMargin=18)
    story = []

    # Title Page
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("Q//Horizon 2026", title_style))
    story.append(Paragraph("Complete Code Explanation", title_style))
    story.append(Spacer(1, 0.5 * inch))
    story.append(Paragraph("Electrical Grid Stability Classification", h2_style))
    story.append(Paragraph("Quantum vs Classical Machine Learning", h2_style))
    story.append(Spacer(1, 1 * inch))
    story.append(Paragraph("Every concept explained twice:<br/>"
                          "<font color='green'>ELI5 (Like I'm 5)</font> + "
                          "<font color='purple'>Nerd (Technical Deep-Dive)</font>", 
                          styles['Normal']))
    story.append(PageBreak())

    # Table of Contents
    story.append(Paragraph("Table of Contents", h1_style))
    toc_items = [
        "1. Project Overview",
        "2. The Dataset (UCI Electrical Grid Stability)",
        "3. Data Preprocessing (data_prep.py)",
        "4. The Frozen Contract (contract.md)",
        "5. Quantum Trainer (vqc_trainer.py)",
        "6. Circuit Metrics (circuit_metrics.py)",
        "7. Model Implementations",
        "   7.1 Angle Encoding VQC (person1_models.py)",
        "   7.2 Dense Angle VQC (person2_models.py)",
        "   7.3 Amplitude Encoding VQC (person3_models.py)",
        "   7.4 Data Re-uploading VQC (person4_models.py)",
        "8. Classical Baselines",
        "9. Evaluation & Results (evaluate.py)",
        "10. Testing Strategy",
        "11. Results Summary",
        "12. Key Takeaways",
    ]
    for item in toc_items:
        story.append(Paragraph(item, styles['Normal']))
    story.append(PageBreak())

    # 1. Project Overview
    add_section(story,
        "1. Project Overview",
        "We're building a computer program that learns to tell if an electrical power grid is stable or unstable. "
        "We make TWO programs: one using a 'quantum computer' (special physics-based computer) and one using a "
        "regular computer. Then we see which one does better!",
        "This project implements Variational Quantum Classifiers (VQCs) using PennyLane's default.qubit simulator "
        "with PyTorch backpropagation. The classical baselines include Logistic Regression, Random Forest, RBF-SVM, "
        "and a parameter-matched MLP. All models are trained on the same frozen 1200/300/500 stratified split "
        "with identical preprocessing (StandardScaler for classical, MinMaxScaler[0,π] for quantum angle encoding). "
        "The experiment follows a strict contract: no test-set access before config freeze, 3 fixed seeds (42, 100, 2026), "
        "selection by mean validation macro-F1, and circuit decomposition to elementary gates {RX, RY, RZ, CNOT}.")

    # 2. Dataset
    add_section(story,
        "2. The Dataset (UCI Electrical Grid Stability)",
        "Imagine a power grid with 10,000 different weather/power situations. Each situation has 14 measurements "
        "(like temperature, power output, etc.). We want to predict: will the grid stay stable or become unstable? "
        "We remove 2 cheating columns: 'stab' (directly tells the answer) and 'p1' (redundant math). We keep 11 useful measurements.",
        "Source: UCI ML Repository, Electrical Grid Stability (ID 449), 10,000 rows × 14 columns. "
        "SHA256: 7afc3154... Target leakage removed: 'stab' (continuous stability score, sign determines stabf) and "
        "'p1' (power conservation: p1 = -(p2+p3+p4) to 6.2e-15). Final 11 features: tau1-4 (reaction times), "
        "p2-4 (power outputs), g1-4 (decarbonization targets). Binary target: stable=1 (36.2%), unstable=0 (63.8%). "
        "Class imbalance handled via pos_weight = n_neg/n_pos in BCEWithLogitsLoss.")

    # 3. Data Prep
    add_section(story,
        "3. Data Preprocessing (data_prep.py)",
        "This script is like a kitchen prep station. It takes raw ingredients (10,000 rows), washes them (removes cheating columns), "
        "cuts them into portions (1200 train, 300 validation, 500 test), and seasons them (scales numbers to similar ranges). "
        "The train scaler is saved so we can season the val/test data the SAME way without peeking at their answers.",
        "Implements frozen pipeline: (1) Drop stab/p1, encode stabf→{0,1}. (2) StratifiedShuffleSplit seed=42: "
        "1200/300/500 from 10,000. (3) Fit StandardScaler on TRAIN only (z-score: (x-μ)/σ). (4) Fit MinMaxScaler(0,π) "
        "on TRAIN only for quantum angle encoding (linear map to [0,π]). (5) Compute Mutual Information on TRAIN only "
        "(random_state=42), save top-8 indices for 8-qubit angle encoding. Outputs: data_splits.npz (indices + scaled arrays), "
        "scalers.pkl, top8_features.json. Reproducibility: re-running produces byte-identical indices and arrays.")
    story.append(PageBreak())

    # 4. Contract
    add_section(story,
        "4. The Frozen Contract (contract.md)",
        "Think of this as the rulebook that everyone must follow. It says: 'Use these exact settings, never look at test answers "
        "until the very end, and if you change anything, you're cheating.' This keeps the experiment fair and honest.",
        "Single source of truth for all workers. Defines: (a) Data protocol (11 features, 1200/300/500 split seed=42). "
        "(b) Trainer hyperparameters (Adam lr=0.01, batch=32, max 60 epochs, early stop patience=8 on val macro-F1, "
        "BCEWithLogitsLoss with pos_weight, output_scale*<Z0>+output_bias readout). (c) Leakage guard: final=True required "
        "for test evaluation. (d) Unique model_name per config (angle_L2, dense_L3, amp_L4, reup_R2...). "
        "(e) CSV columns exact: model_name, model_type, encoding, qubits, num_features, layers, trainable_params, "
        "circuit_depth, two_qubit_gates, train_time_sec, seed, val_f1, test_acc, test_f1, test_roc_auc. "
        "(f) Circuit metrics: decompose to {RX,RY,RZ,CNOT}, verify decomposed_ok=True. (g) Tuning on val only, "
        "test evaluated once after freeze (Fri Nov 27 15:00 Cairo).")

    # 5. VQC Trainer
    add_section(story,
        "5. Quantum Trainer (vqc_trainer.py)",
        "This is the main 'coach' that trains our quantum athletes. It gives them practice problems (training data), "
        "checks their performance on a practice test (validation), and ONLY at the very end lets them take the real exam (test). "
        "It uses a special 'quantum gym' (PennyLane simulator) and a smart training method called Adam.",
        "VQCTrainer class: wraps PennyLane qnode (default.qubit, backprop diff). Circuit: build_circuit(x, weights) → expval(PauliZ(0)). "
        "Readout: logit = output_scale * expval + output_bias (both trainable nn.Parameters). Loss: BCEWithLogitsLoss(pos_weight=n_neg/n_pos). "
        "Optimizer: Adam(lr=0.01). Scheduler: ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-4). "
        "Early stopping: patience=8 on mean val macro-F1. Seeds: [42,100,2026]. Batch=32. Max epochs=60. "
        "Leakage guard: if final=False (default), test arrays never touched. Metrics: accuracy, macro-F1, ROC-AUC (positive=stable=1). "
        "CSV writer: idempotent dedup on (model_name, seed). Predictions saved as {model_name}_seed{seed}.npy (shape [500], P(stable=1)).")

    # 6. Circuit Metrics
    add_section(story,
        "6. Circuit Metrics (circuit_metrics.py)",
        "Quantum circuits are built from 'gates' (like LEGO pieces). This module counts how many pieces we need and how 'deep' "
        "the circuit is (like measuring the height of a LEGO tower). We only allow 4 basic gate types: RX, RY, RZ, CNOT. "
        "If a fancy gate like AmplitudeEmbedding is used, we decompose it into these basics and verify nothing fancy remains.",
        "Uses qml.specs(expanded_qnode) to get gate counts after decomposition. Decomposes: AngleEmbedding→RY/RX/RZ per qubit, "
        "AmplitudeEmbedding→Mottonen-style state prep (expanded via qml.transforms.decompose), StronglyEntanglingLayers→already CNOT+rotations. "
        "Returns: circuit_depth (longest path), two_qubit_gates (CNOT count), gate_inventory (dict of gate→count), decomposed_ok (bool). "
        "verify_decomposition() asserts no AmplitudeEmbedding/MottonenStatePreparation/StatePrep remain. All-to-all connectivity assumed (simulator, no SWAP overhead).")
    story.append(PageBreak())

    # 7. Models
    story.append(Paragraph("7. Model Implementations", h1_style))
    story.append(Paragraph("We test 4 quantum encodings and 4 classical models, all trained with identical protocol.", styles['Normal']))
    story.append(Spacer(1, 0.2 * inch))

    # 7.1 Angle
    add_section(story,
        "7.1 Angle Encoding VQC (person1_models.py)",
        "Like shining a flashlight at 8 dials (one per qubit) where the angle of each dial encodes one feature value. "
        "Then we add layers of quantum gates that mix the dials together. 2 or 3 layers tested.",
        "8 qubits, AngleEmbedding(rotation='Y') on MI top-8 features (1-to-1 mapping: feature i → RY(angle) on qubit i). "
        "Ansatz: StronglyEntanglingLayers(n_layers=L, wires=range(8)). Trainable params: 24L + 2 (8 qubits × 3 angles/layer + output scale/bias). "
        "L=2: 50 params, L=3: 74 params. Input: X_*_amp[:, top8] (MinMaxScaler[0,π] on train). "
        "StateSavingVQCTrainer subclass saves best weights to .pt for reproducibility. Results: L3 val-F1 0.845 → test-F1 0.776.")

    # 7.2 Dense
    add_section(story,
        "7.2 Dense Angle VQC (person2_models.py)",
        "Instead of 1 feature per qubit, we cram more info: 6 features on 6 qubits (first 6 RY gates), then 5 more features "
        "as RZ rotations. It's like packing a denser signal into the same number of quantum bits.",
        "6 qubits. Encoding: RY(x[0..5]) on qubits 0-5, RZ(x[6..10]) on qubits 0-4 (11 features total). "
        "Ansatz: StronglyEntanglingLayers(n_layers=L). Params: 18L+2 (L2=38, L3=56). "
        "Matched classical MLP: 1 hidden layer, 13h+1 params (h=3→40 matches L2+2, h=4→53 matches L3-3). "
        "Results: dense_L3 val-F1 0.707 → test 0.651; mlp_L3 val 0.862 → test 0.833 (classical wins).")

    # 7.3 Amplitude
    add_section(story,
        "7.3 Amplitude Encoding VQC (person3_models.py)",
        "Imagine encoding an entire book's worth of data into the 'amplitude' (height) of quantum waves. "
        "A 4-qubit system can store 2^4=16 numbers in its wave heights. We pad to 16, normalize, and let quantum gates process it.",
        "4 qubits. AmplitudeEmbedding(features=x, wires=range(4), pad_with=0.0, normalize=True) — encodes 11 features into 16 amplitudes (pad 5 zeros). "
        "State prep decomposed via Mottonen construction (verified: no AmplitudeEmbedding remains, decomposed_ok=True). "
        "Ansatz: StronglyEntanglingLayers(L). Params: 12L+2 (4 qubits × 3 angles/layer + output scale/bias; L2=26, L3=38, L4=50). "
        "Circuit depth higher (60-73) due to state prep. Results: amp_L4 val-F1 0.646 (best quantum 4q), but RBF-SVM val 0.943 beats all.")

    # 7.4 Re-uploading
    add_section(story,
        "7.4 Data Re-uploading VQC (person4_models.py)",
        "Like re-reading the same book multiple times with different colored glasses each time. Each 'block' re-encodes "
        "all 11 features (RY, RZ, RX rotations) then applies entangling gates. More blocks = more chances to learn patterns.",
        "4 qubits. Each block: RY(x[0..3]) on q0-3, RZ(x[4..7]) on q0-3, RX(x[8..10]) on q0-2, then StronglyEntanglingLayers(1 layer). "
        "R blocks (R=2,3,4). Params: 26, 38, 50. Circuit depth: 20, 30, 40. 2q gates: 8, 12, 16. "
        "Classical baseline: LogReg tuned on val (C=1.0 selected). Results: reup_R4 val-F1 0.536; LogReg val 0.805 (classical wins).")
    story.append(PageBreak())

    # 8. Classical
    add_section(story,
        "8. Classical Baselines",
        "These are our 'regular computer' competitors. We give them the exact same data and training rules. "
        "Random Forest is like asking 100 trees for votes. SVM draws a boundary. LogReg draws a line. MLP is a mini neural network.",
        "All use StandardScaler-transformed features (X_*_std), same 1200/300/500 split, same 3 seeds. "
        "Hyperparameters tuned on VALIDATION ONLY: RF grid (n_estimators × max_depth), SVM grid (C × gamma), LogReg C grid, MLP hidden size matched to VQC param count. "
        "Selection: mean val macro-F1 across seeds. Test evaluated once with final=True. "
        "Results: RBF-SVM (C=100, gamma=0.01) val-F1 0.943 → test 0.921, ROC-AUC 0.981. "
        "RF val 0.870 → test 0.889. LogReg val 0.805 → test 0.793. MLP_L3 val 0.862 → test 0.833.")

    # 9. Evaluation
    add_section(story,
        "9. Evaluation & Results (evaluate.py)",
        "After all training, this script collects everyone's scores, makes a big comparison table, draws 4 charts, "
        "and runs a fair timing test (one model at a time, same machine). It's like the final scoreboard and highlight reel.",
        "Generates: (1) master_table.csv (14 models × mean±std across 3 seeds for val_f1, test_acc, test_f1, test_roc_auc). "
        "(2) 4 figures: fig1 (F1 vs 2q gates scatter), fig2 (grouped bars F1 & AUC with error bars), "
        "fig3 (training time vs qubit width + per-model bars), fig4 (ROC curves + confusion matrices for best quantum vs best classical). "
        "(3) serial_timing_benchmarks.csv: classical (LogReg, RF, SVM) 3 seeds each + quantum (angle_L2, dense_L2, amp_L2, reup_R2) 1 seed each, 5 epochs. "
        "Results show classical RBF-SVM (F1=0.921) outperforms best quantum angle_L3 (F1=0.776), but quantum models show different scaling behavior.")

    # 10. Testing
    add_section(story,
        "10. Testing Strategy",
        "We have 25 automated tests that check everything works: no cheating (test data untouched until the end), "
        "splits are correct, scalers fit properly, and CSV files don't get duplicate rows if we run twice.",
        "pytest suite (tests/): test_data_prep.py (leakage, split sizes, reproducibility, MI seed), "
        "test_vqc_trainer.py (ROC-AUC positive class, model_name uniqueness, qubit limit ≤10, CSV columns, "
        "leakage guard final=False, idempotency re-run→3 rows not 6), test_circuit_metrics.py (decomposition, decomposed_ok). "
        "All 25 tests pass. CI-ready: no test touches test set before freeze, deterministic seeds, idempotent CSV writes.")
    story.append(PageBreak())

    # 11. Results
    add_section(story,
        "11. Results Summary",
        "Quantum models learned something (best F1 ~0.78), but classical models did better (RBF-SVM F1 ~0.92). "
        "This is honest: on this dataset with 11 features and 1200 training samples, classical methods are stronger. "
        "Quantum advantage would need more qubits, better encodings, or different data.",
        "Best quantum: angle_L3 (8q, L=3) val-F1 0.845, test-F1 0.776, test-ROC-AUC 0.883. "
        "Best classical: RBF-SVM val-F1 0.943, test-F1 0.921, test-ROC-AUC 0.981. "
        "All 10 quantum configs: decomposed_ok=True, elementary gates only {RX,RY,RZ,CNOT}. "
        "AmplitudeEmbedding state-prep verified (no MottonenStatePreparation remains). "
        "Fair comparison: identical splits, scalers fit on train only, MI on train only, same seeds, val-only tuning. "
        "Conclusion: Quantum models show promise but don't beat classical on this task. Honest negative result is valuable.")

    # 12. Takeaways
    add_section(story,
        "12. Key Takeaways",
        "1) Quantum isn't magic—it needs the right problem. 2) Honest experiments matter more than flashy results. "
        "3) Classical baselines keep us grounded. 4) Good code practices (tests, contracts, reproducibility) make science trustworthy.",
        "Technical: VQCs with angle/amplitude/re-uploading encodings on ≤10 qubits can learn binary classification, "
        "but classical RBF-SVM/LogReg outperform on UCI Electrical Grid Stability (10k samples, 11 features). "
        "Circuit metrics (depth, 2q gates) provide hardware-relevant cost estimates. "
        "Reproducibility: frozen contract, deterministic seeds, idempotent pipelines, comprehensive tests. "
        "Future work: larger qubit counts, quantum kernels, different datasets where quantum may excel (e.g., quantum chemistry, optimization).")

    # Build
    doc.build(story)
    print(f"PDF generated: {OUTPUT_PDF}")

if __name__ == "__main__":
    build_pdf()
