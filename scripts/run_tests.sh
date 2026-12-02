#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}src"

python -m pytest -q
python scripts/check_public_tree.py
python scripts/reproduce.py all --validate-only
python scripts/validate_results.py
