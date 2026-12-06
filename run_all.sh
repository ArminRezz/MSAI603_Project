#!/usr/bin/env bash
# Calls src/entire_pipeline.py. That file is the order: data in, features, models, results.
#
#   bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}

mkdir -p outputs/logs
$PY src/entire_pipeline.py 2>&1 | tee outputs/logs/pipeline.txt
echo; echo "Done. Validation table: outputs/04_validation/results.md"
echo "Test:  python src/write_top1_report.py --split test"
echo "Further tests, after fit:  bash run_heldout_framework.sh"
echo "                               bash run_who_and_when.sh"
