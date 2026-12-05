#!/usr/bin/env bash
# Full pipeline. Usage:
#   bash run_all.sh            # real data
#   bash run_all.sh --smoke    # 1-2 minute test on synthetic data, in a temporary copy
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
PY=${PY:-python}

if [[ "${1:-}" == "--smoke" ]]; then
  # Runs on a copy of the code, so this folder's data/ and outputs/ are never touched.
  PY="$(command -v "$PY")"
  [[ "$PY" = /* ]] || PY="$PWD/$PY"
  SMOKE_DIR="$(mktemp -d)"
  trap 'rm -rf "$SMOKE_DIR"' EXIT
  cp -R src run_all.sh "$SMOKE_DIR/"
  cd "$SMOKE_DIR"
  "$PY" src/s01_download.py --synthetic
  "$PY" src/s02_build.py
  "$PY" src/s03_baselines.py
  "$PY" src/s04_embed.py
  "$PY" src/s05_neural.py --seeds 0 --epochs 3
  "$PY" src/s06_report.py
  echo; echo "SMOKE TEST PASSED (temporary copy; nothing in this folder was changed)"
  exit 0
fi

mkdir -p outputs
$PY src/s01_download.py 2>&1 | tee outputs/log_01_download.txt
$PY src/s02_build.py --heldout --drop debate --half-heldout magentic-one 2>&1 | tee outputs/log_02_build.txt
$PY src/check_build.py  2>&1 | tee outputs/log_02b_check.txt
$PY src/s03_baselines.py 2>&1 | tee outputs/log_03_baselines.txt
$PY src/s04_embed.py    2>&1 | tee outputs/log_04_embed.txt
$PY src/s05_neural.py   2>&1 | tee outputs/log_05_neural.txt
$PY src/s06_report.py   2>&1 | tee outputs/log_06_report.txt
echo; echo "Done. Progress-report material: outputs/results_val.md, outputs/data_stats.md, outputs/figures/"
