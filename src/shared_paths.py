"""Shared file paths. Import a name from here instead of typing the path.

Raw is the downloaded log. Native is runs.pkl and steps.pkl. Models read Native.

outputs/ is one folder per pipeline step. Step 2 writes into data/, not outputs/.

  01_data_in/                  step 1 summaries
  03_fit/scores/<split>/       one score file per model. The folder name is the split.
  03_fit/                      fit notes: coefficients, importance, training logs, training curves
  04_validation/               step 4 table
  05_test/                     step 5 table
  further_heldout_framework/   half of magentic-one
  further_who_and_when/        Who&When table
  logs/                        the run log, and a line each time a table is written
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Folders. SAVED_MODELS is the fitted weights in data/models, not src/s03_models.
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATA_IN_DIR = OUTPUT_DIR / "01_data_in"
FIT_DIR = OUTPUT_DIR / "03_fit"
LOGS_DIR = OUTPUT_DIR / "logs"
SAVED_MODELS = DATA_DIR / "models"

# The markdown table for one split. Scores for that split stay in 03_fit/scores/.
REPORT_DIRS = {
    "validation": OUTPUT_DIR / "04_validation",
    "test": OUTPUT_DIR / "05_test",
    "heldout_framework": OUTPUT_DIR / "further_heldout_framework",
    "who_and_when": OUTPUT_DIR / "further_who_and_when",
}

for _path in (DATA_DIR, OUTPUT_DIR, DATA_IN_DIR, FIT_DIR, LOGS_DIR, SAVED_MODELS,
              DATA_DIR / "whowhen_pro", DATA_DIR / "who_and_when"):
    _path.mkdir(parents=True, exist_ok=True)

# Who&When Pro. Raw is the downloaded log. Native is runs.pkl and steps.pkl. Models read Native.
PRO_RAW_RUNS = DATA_DIR / "whowhen_pro" / "downloaded_runs.pkl"  # Raw. One row per run, Hugging Face columns
PRO_RUNS = DATA_DIR / "whowhen_pro" / "runs.pkl"                # Native run row. question, label_idx, split
PRO_STEPS = DATA_DIR / "whowhen_pro" / "steps.pkl"              # Native step row. label is 1 on the decisive step
PRO_SENTENCE_VECTORS = DATA_DIR / "whowhen_pro" / "sentence_vectors.npz"  # features, not Raw or Native

# Human-label experiment, src/experiment_who_and_when/. Native only. The Raw parquet files are not saved. Never used to train.
WHO_RUNS = DATA_DIR / "who_and_when" / "runs.pkl"               # Native run row
WHO_STEPS = DATA_DIR / "who_and_when" / "steps.pkl"             # Native step row
WHO_SENTENCE_VECTORS = DATA_DIR / "who_and_when" / "sentence_vectors.npz"

# After fit, a score file is written for each of these splits.
# The setting is chosen on validation one-guess accuracy. entire_pipeline.py tables only that split.
# test and heldout_framework are scored in the same pass. Quote them with write_top1_report.py --split.
SEED = 0
EVAL_SPLITS = ["validation", "test", "heldout_framework"]


def scores_dir(split):
    """Step 3 scores for one split, including who_and_when once that further test is scored."""
    return FIT_DIR / "scores" / split


def report_dir(split):
    """The markdown table, the csv, and the two figures for one split."""
    path = REPORT_DIRS[split]
    path.mkdir(parents=True, exist_ok=True)
    return path
