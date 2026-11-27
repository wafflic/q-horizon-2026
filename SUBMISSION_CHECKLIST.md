# Q//Horizon 2026 Submission Checklist

## ✅ Code Repository (Due: Nov 28, 23:59 Cairo)

- [x] **Source code**: All in `src/` (data_prep, vqc_trainer, circuit_metrics, person1-4_models, evaluate, generate_pdf)
- [x] **Scripts**: `scripts/` (run_person1, run_person4, run_smoke, pilot_timing)
- [x] **Tests**: `tests/` (25/25 pass with `pytest tests/ -v`)
- [x] **README**: `README.md` with quick start, structure, results
- [x] **Requirements**: `requirements.txt` (8 direct deps, pinned versions)
- [x] **Frozen data**: `data/processed/` (data_splits.npz, scalers.pkl, top8_features.json)
- [x] **Results**: `results/metrics.csv` (60 rows), `results/master_table.csv`, 45 model states, 45 predictions
- [x] **Figures**: `figures/` (4 PNG + 4 PDF)
- [x] **Contract**: `docs/contract.md` (frozen protocol)
- [x] **AI usage**: `AI_USAGE_LOG.md` (all phases documented)

## ✅ Report (Max 4 pages, PDF)

- [x] **Draft**: `Q_Horizon_2026_Report.md` (1200 words, structured)
- [ ] **Convert to PDF**: Use pandoc or LaTeX (pending)
- [ ] **Add figures**: Embed fig1-fig4 (pending)
- [ ] **Team names**: Fill in [Team Member 1-4] (pending)

## ✅ Presentation (5 min + 3 min Q&A, Nov 30)

- [x] **Slides**: `slides/Q_Horizon_2026_Slides.md` (9 slides + speaker notes)
- [ ] **Convert to PPTX/PDF**: Use reveal.js or PowerPoint (pending)
- [ ] **Backup slides**: Add detailed results, training curves (pending)
- [ ] **Rehearse**: Practice 5-min timing (pending)

## ✅ Complete Code Explanation PDF

- [x] **Generated**: `Q_Horizon_2026_Complete_Code_Explanation.pdf` (16KB)
- [x] **Covers**: Every file with ELI5 + technical explanation

## 📊 Results Summary

| Metric | Value |
|--------|-------|
| Quantum configs | 10 (4 encodings × 2-3 layers) |
| Classical configs | 4 (LogReg, RF, RBF-SVM, MLP) |
| Total runs | 42 (14 configs × 3 seeds) |
| Best quantum | angle_L3: test-F1 0.776 |
| Best classical | RBF-SVM: test-F1 0.921 |
| Tests passing | 25/25 |
| Circuit metrics | All decomposed_ok=True |

## 🎯 Rubric Alignment (Target: 100/100)

| Criterion | Points | Status |
|-----------|--------|--------|
| Working solution | 20 | ✅ Reproducible, tested |
| Quantum model design | 20 | ✅ 4 encodings explained |
| Fair comparison | 20 | ✅ Identical protocol |
| Depth of insight | 15 | ✅ Honest negative result |
| Code/report quality | 10 | ✅ Clean, documented |
| Presentation | 15 | ⏳ Pending delivery |

## 📅 Timeline

- **Nov 27, 15:00**: Experiment freeze ✅
- **Nov 28, 21:00**: Report/repo due (Cairo) ⏳
- **Nov 28, 23:59**: Submission deadline ⏳
- **Nov 30**: Closing event presentations ⏳

## 🚀 Next Steps

1. Convert report MD → PDF (with figures)
2. Convert slides MD → PPTX
3. Fill in team member names
4. Submit via [link to be added]
5. Rehearse presentation

---

*Generated: Nov 27, 2026 04:30 Cairo*
