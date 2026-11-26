# AI Usage Log

Team project Q//Horizon 2026. Every entry records: tool, task, and how the output was verified.
Entries are added by the coordinator only. "Human review" stays "pending" until a teammate personally checks the item; the team confirms all rows before submission.

| Date (Cairo) | Who | Tool | Task | How output was verified | Human review |
|---|---|---|---|---|---|
| Thu Nov 26 20:30 | Coordinator (OpenCode agent, Orca) | Auto: chatgpt-chain | Extracted full text of both competition PDFs to docs/rubric_extract.txt and docs/master_plan_extract.txt (pymupdf) because agent models cannot read PDFs | Read both extracts in full; page counts match the PDFs (4 and 12); content spot-checked against PDF page structure | pending — team confirm |
| Thu Nov 26 21:30 | phase0-audit worker (OpenCode agent, Orca) | Auto: chatgpt-chain | Phase 0 audit: environment inventory, dataset download + verification, pilot script authoring, rubric/plan conflict review. Full report: scratch/audit/REPORT.md on branch wafflic/phase0-audit, commit 203cf471 | All reported numbers are program outputs of committed scripts (env_audit.py, dataset_check.py); pilot explicitly reported NOT MEASURED with blocking reason; no fabricated results | pending — team confirm |
| Thu Nov 26 21:45 | Coordinator (OpenCode agent, Orca) | Auto: chatgpt-chain | Independently verified Phase 0 evidence: dataset sha256 (7afc3154…a83, 2,417,871 bytes), py -0p interpreter list, pilot script presence | Re-ran Get-FileHash, py -0p, Test-Path locally; all matched the audit's claims exactly | pending — team confirm |
