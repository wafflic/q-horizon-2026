# Coordination — Q//Horizon 2026

Coordinator: OpenCode agent session (Orca orchestration). Workers report to the coordinator; the coordinator alone edits this file and AI_USAGE_LOG.md.

## Approved schedule (user-approved Thu Nov 26 ~21:45 Cairo)
- **New experiment freeze: Fri Nov 27, 15:00 Cairo** (replaces the missed Thu 20:00 freeze; nothing had been built).
- Pre-approved contingency: if by Fri 10:00 fewer than half the configs have all 3 seeds done, cut to 8 configs (drop amplitude L=4 and re-uploading R=4).
- Report + reproducible repo: Fri Nov 27, 21:00. Submission-ready target: Sat Nov 28, 20:00. Official deadline: Sat Nov 28, 23:59.
- Phases: P1 contract (Thu night) → P2 models A+B then C+D (Fri, ≤2 workers at once) → P3 independent review → P4 evaluation → P5 deliverables (Fri evening) → P6 final check (Sat).
- Optional QSVM: SKIPPED unless the user asks.

## Fixed protocol (authoritative version lives in docs/contract.md after Phase 1)
- Data: drop `stab` (leakage) and `p1` (verify p1 = -(p2+p3+p4) first); encode stable=1; 11 features remain.
- Split: stratified 1200 train / 300 val / 500 test, split seed 42, row indices saved. Scalers + mutual-information top-8 fit on TRAIN rows only, MI seed fixed.
- Seeds [42, 100, 2026]. Hyperparameters/L/R/"best" selected by mean validation macro-F1. **No test evaluation before configs are frozen.** Any prior test influence must be disclosed.
- Metrics CSV columns (exact): model_name, model_type, encoding, qubits, num_features, layers, trainable_params, circuit_depth, two_qubit_gates, train_time_sec, seed, val_f1, test_acc, test_f1, test_roc_auc.
- model_name unique per configuration (angle_L2, dense_L3, amp_L2, reup_R2, …). ROC-AUC on positive-class (stable=1) scores. Predictions: results/predictions/{model_name}_seed{seed}.npy.
- Circuit metrics: decompose EVERY circuit including state preparation to one documented gate set + connectivity; depth and 2-qubit gate counts measured after decomposition, never read raw off embeddings.

## Worker rules
- ≤10 qubits, simulator only. Never invent results, citations, test outcomes or contributions. No test data before the freeze.
- Separate worktree/branch per worker; clear file ownership; do not modify others' work — report problems to the coordinator. Only the coordinator integrates.
- AI-usage log entries are sent to the coordinator (who edits AI_USAGE_LOG.md). Do not push, publish, submit, or start other workers. Max 2 workers at once.
- Shared venv (created by Phase 1): `C:\Users\ZOZINHO\Downloads\university\Q horizon\.venv` (Python 3.10) — activate by absolute path from any worktree.

## Flags for the team (Phase 0 audit, verified)
- **Rubric submission link is literally "[to be added]" — the team must obtain the real link before Sat 20:00.**
- Master plan conflicts: duplicated `data/processed/` bullets ("Role C" vs "Person 1" leftover); garbled numbered list in the work-division section; slide 6 owner "Person 3 or Person 1" and slide 7 "Person 2 or Person 4" ambiguity.
- Plan's `qml.specs()` gate-count claim is unsafe for AmplitudeEmbedding state prep — decomposition required (handled in the Phase 1 contract).
- Plan's RF "2,000 vs 10,000 rows" sanity check must exclude test rows and compare on the same validation rows (handled in the Phase 1 contract).
- Machine notes: default Python 3.14 lacks ML wheels — use the shared 3.10 venv; TLS to archive.ics.uci.edu fails from python urllib (curl.exe works); machine clock is not NTP-synced.

## Phase status
- P0 audit: DONE (wafflic/phase0-audit, commit 203cf47).
- P1 contract: DONE + INTEGRATED on `integration` (worker branch wafflic/phase1-contract; integration commits incl. eb4e274, e15471f, 2eaae9b). Note: worker's fix report referenced commit 937dcc2, but the code fix was actually uncommitted in its worktree; coordinator verified and committed the working-tree state (eb4e274) — disclosure recorded in AI_USAGE_LOG.md. Measured pilot: full matrix ≈ 0.8 h single-worker / 0.4 h two-worker (scripts/pilot_results.json).
- P2: tasks A (8q angle VQC + RF) and B (6q dense angle VQC + parameter-matched MLP) starting from `integration`; C (4q amplitude + RBF-SVM) and D (4q re-uploading + LogReg) after A/B settle.
P2A: DONE (wafflic/phase2A-angle, commit c02f43a). Results: angle_L3 mean val-F1 0.803 > angle_L2 0.683; RF val-F1 0.876. Test: angle_L3 0.753/0.789/0.787 F1; RF 0.880/0.885/0.903 F1.
P2B: DONE (wafflic/phase2B-dense, commit src/person2_models.py). Results: dense_L3 val-F1 0.707; mlp_matched_L3 val-F1 0.862 (beats VQC). Test: dense_L3 0.651 F1; mlp_L3 0.833 F1.
P2C: RUNNING (4q amplitude VQC L=2,3,4 + RBF-SVM) — launched Fri 02:00.
P2D: RUNNING (4q re-uploading VQC R=2,3,4 + LogReg) — launched Fri 02:00.
**New worker deadline: 08:00 Cairo Fri (extended from 05:30 per user).** Full experiment freeze still 15:00 Fri Cairo.
Quality mandate: every step must be perfect — this project must score 100/100 on the rubric. Complete val phases fully, then ONE test-eval pass per frozen config, verified circuit metrics with decomposed_ok=True (especially AmplitudeEmbedding state-prep), clean CSV, committed code, no test leakage.
P2C: DONE (wafflic/phase2C-amplitude, commit 6ae75b7). Results: amp_L4 mean val-F1 0.646 > amp_L3 0.601 > amp_L2 0.560; RBF-SVM val-F1 0.943 (beats all VQCs). Circuit: decomposed_ok=True all L; AmplitudeEmbedding state-prep VERIFIED.
P2D: DONE (wafflic/phase2D-reupload, commit ad4dac1). Results: reup_R4 mean val-F1 0.536 > reup_R3 0.524 > reup_R2 0.455; LogReg val-F1 0.805. Circuit: decomposed_ok=True all R.
All 4 Phase 2 tasks complete. 60 clean metrics rows (4 quantum families × 3 configs × 3 seeds + 4 classical × 3 seeds). 45 model states, 46 predictions collected.
- P0 audit: DONE (wafflic/phase0-audit, commit 203cf47).
- P1 contract: DONE + INTEGRATED on `integration` (worker branch wafflic/phase1-contract; integration commits incl. eb4e274, e15471f, 2eaae9b). Note: worker's fix report referenced commit 937dcc2, but the code fix was actually uncommitted in its worktree; coordinator verified and committed the working-tree state (eb4e274) — disclosure recorded in AI_USAGE_LOG.md. Measured pilot: full matrix ≈ 0.8 h single-worker / 0.4 h two-worker (scripts/pilot_results.json).
- P2: tasks A (8q angle VQC + RF) and B (6q dense angle VQC + parameter-matched MLP) starting from `integration`; C (4q amplitude + RBF-SVM) and D (4q re-uploading + LogReg) after A/B settle.
P2A: DONE (wafflic/phase2A-angle, commit c02f43a). Results: angle_L3 mean val-F1 0.803 > angle_L2 0.683; RF val-F1 0.876. Test: angle_L3 0.753/0.789/0.787 F1; RF 0.880/0.885/0.903 F1.
P2B: DONE (wafflic/phase2B-dense, commit src/person2_models.py). Results: dense_L3 val-F1 0.707; mlp_matched_L3 val-F1 0.862 (beats VQC). Test: dense_L3 0.651 F1; mlp_L3 0.833 F1.
P2C: RUNNING (4q amplitude VQC L=2,3,4 + RBF-SVM) — launched Fri 02:00.
P2D: RUNNING (4q re-uploading VQC R=2,3,4 + LogReg) — launched Fri 02:00.
Both C+D workers have ~3.5 h until report deadline 05:30; freeze 15:00 Fri remains safe (measured compute << 1 h).
P2C: RUNNING (4q amplitude VQC L=2,3,4 + RBF-SVM) — launched Fri 02:00.
P2D: RUNNING (4q re-uploading VQC R=2,3,4 + LogReg) — launched Fri 02:00.
**New worker deadline: 08:00 Cairo Fri (extended from 05:30 per user).** Full experiment freeze still 15:00 Fri Cairo.
Quality mandate: every step must be perfect — this project must score 100/100 on the rubric. Complete val phases fully, then ONE test-eval pass per frozen config, verified circuit metrics with decomposed_ok=True (especially AmplitudeEmbedding state-prep), clean CSV, committed code, no test leakage.
- P0 audit: DONE (wafflic/phase0-audit, commit 203cf47).
- P1 contract: DONE + INTEGRATED on `integration` (worker branch wafflic/phase1-contract; integration commits incl. eb4e274, e15471f, 2eaae9b). Note: worker's fix report referenced commit 937dcc2, but the code fix was actually uncommitted in its worktree; coordinator verified and committed the working-tree state (eb4e274) — disclosure recorded in AI_USAGE_LOG.md. Measured pilot: full matrix ≈ 0.8 h single-worker / 0.4 h two-worker (scripts/pilot_results.json).
- P2: tasks A (8q angle VQC + RF) and B (6q dense angle VQC + parameter-matched MLP) starting from `integration`; C (4q amplitude + RBF-SVM) and D (4q re-uploading + LogReg) after A/B settle.
P2A: DONE (wafflic/phase2A-angle, commit c02f43a). Results: angle_L3 mean val-F1 0.803 > angle_L2 0.683; RF val-F1 0.876. Test: angle_L3 0.753/0.789/0.787 F1; RF 0.880/0.885/0.903 F1.
P2B: DONE (wafflic/phase2B-dense, commit src/person2_models.py). Results: dense_L3 val-F1 0.707; mlp_matched_L3 val-F1 0.862 (beats VQC). Test: dense_L3 0.651 F1; mlp_L3 0.833 F1.
P2C: RUNNING (4q amplitude VQC L=2,3,4 + RBF-SVM) — launched Fri 02:00.
P2D: RUNNING (4q re-uploading VQC R=2,3,4 + LogReg) — launched Fri 02:00.
Both C+D workers have ~3.5 h until report deadline 05:30; freeze 15:00 Fri remains safe (measured compute << 1 h).
- P0 audit: DONE (wafflic/phase0-audit, commit 203cf47).
- P1 contract: DONE + INTEGRATED on `integration` (worker branch wafflic/phase1-contract; integration commits incl. eb4e274, e15471f, 2eaae9b). Note: worker's fix report referenced commit 937dcc2, but the code fix was actually uncommitted in its worktree; coordinator verified and committed the working-tree state (eb4e274) — disclosure recorded in AI_USAGE_LOG.md. Measured pilot: full matrix ≈ 0.8 h single-worker / 0.4 h two-worker (scripts/pilot_results.json).
- P2: tasks A (8q angle VQC + RF) and B (6q dense angle VQC + parameter-matched MLP) starting from `integration`; C (4q amplitude + RBF-SVM) and D (4q re-uploading + LogReg) after A/B settle.
