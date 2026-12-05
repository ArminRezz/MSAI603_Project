#!/usr/bin/env bash
# Full pipeline. Usage:
#   bash run_all.sh            # real data
#   bash run_all.sh --smoke    # 1-2 minute test on synthetic data (run this first)
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
PY=${PY:-python}

if [[ "${1:-}" == "--smoke" ]]; then
  rm -rf outputs/preds/* outputs/*.json outputs/*.csv outputs/*.md
  $PY src/s01_download.py --synthetic
  $PY src/s02_build.py
  $PY src/s03_baselines.py
  $PY src/s04_embed.py
  $PY src/s05_neural.py --seeds 0 --epochs 3
  $PY src/s06_report.py
  echo; echo "SMOKE TEST PASSED - now run: bash run_all.sh"
  rm -rf outputs/preds/* outputs/*.json outputs/*.csv outputs/*.md data/*.pkl data/*.npz
  exit 0
fi

$PY src/s01_download.py 2>&1 | tee outputs/log_01_download.txt
$PY src/s02_build.py    2>&1 | tee outputs/log_02_build.txt
$PY src/s03_baselines.py 2>&1 | tee outputs/log_03_baselines.txt
$PY src/s04_embed.py    2>&1 | tee outputs/log_04_embed.txt
$PY src/s05_neural.py   2>&1 | tee outputs/log_05_neural.txt
$PY src/s06_report.py   2>&1 | tee outputs/log_06_report.txt
echo; echo "Done. Progress-report material: outputs/results_val.md, outputs/data_stats.md, outputs/figures/"
