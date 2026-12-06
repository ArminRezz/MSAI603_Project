#!/usr/bin/env bash
# Calls src/entire_pipeline.py. That file is the order: data in, features, models, results.
#
#   bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
PY=${PY:-python}

mkdir -p outputs/logs
$PY src/entire_pipeline.py 2>&1 | tee outputs/logs/pipeline.txt
echo; echo "Done. Step 4, validation table: outputs/04_validation/results.md"
echo "Step 5, test:  python src/write_top1_report.py --split test"
echo "Further tests, after step 3:  bash run_heldout_framework.sh"
echo "                               bash run_who_and_when.sh"
