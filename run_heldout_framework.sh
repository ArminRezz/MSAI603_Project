#!/usr/bin/env bash
# Further test. Not the test split, and not a second dataset.
# magentic-one is one value of the framework column: the agent system that wrote the log.
# It is one of the eight in Who&When Pro.
# Data in cut its tasks in half. This table is the half the fit never used.
# The fit already saved the scores. This only writes the table.
#
#   bash run_heldout_framework.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

if [[ ! -d outputs/03_fit/scores/heldout_framework ]] || [[ -z "$(ls -A outputs/03_fit/scores/heldout_framework/*.pkl 2>/dev/null)" ]]; then
  echo "Run the fit first (bash run_all.sh). The held-out scores are saved during fit."
  exit 1
fi

mkdir -p outputs
$PY src/write_top1_report.py --split heldout_framework
echo "Done. Held-out magentic-one table: outputs/further_heldout_framework/results.md"
