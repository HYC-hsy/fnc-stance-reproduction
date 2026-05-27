#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python scripts/00_prepare_data.py
python scripts/01_make_split.py
python scripts/02_run_majority.py
python scripts/03_run_tfidf_logreg.py
python scripts/04_run_tfidf_svm.py
