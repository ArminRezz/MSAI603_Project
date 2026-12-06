#!/usr/bin/env bash
# Further test. Not step 5. Run after step 3.
# Who&When is a second dataset: a person marked the decisive step.
# data, features, score with the Pro weights, then the table.
#
#   bash run_who_and_when.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
PY=${PY:-python}

if [[ ! -f data/models/feature_models.pkl ]]; then
  echo "Run steps 1–3 first (bash run_all.sh). This loads the fitted weights."
  exit 1
fi

mkdir -p outputs
$PY src/experiment_who_and_when/run.py --stage data
$PY src/experiment_who_and_when/run.py --stage features
$PY src/experiment_who_and_when/run.py --stage score
$PY src/write_top1_report.py --split who_and_when
echo "Done. Who&When table: outputs/further_who_and_when/results.md"
