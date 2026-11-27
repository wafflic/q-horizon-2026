#!/usr/bin/env python
"""
Phase 2-D runner (Person 4): 4-qubit data re-uploading VQC (R=2,3,4) + Logistic Regression.

Run from anywhere; output dirs (results/) are relative to the repo root.
Usage:  python scripts/run_person4.py smoke|circuit-metrics|val|test

Protocol (docs/contract.md): smoke (no test) -> val runs (no test) -> freeze configs
-> ONE test-eval pass per frozen config (final=True).
"""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT / "src"))

from person4_models import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
