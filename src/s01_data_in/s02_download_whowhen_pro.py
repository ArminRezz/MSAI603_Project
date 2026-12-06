"""Step 1. Download the Who&When Pro Raw table. Does not build Native rows.

Reads: Hugging Face Leoxx/whowhen_pro, file data/text.jsonl.
Writes: data/whowhen_pro/downloaded_runs.pkl.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from helpers.s01_data_in_native_step import loadj
from s01_data_in.s01_raw_record import COLUMNS
from shared_paths import PRO_RAW_RUNS

REPO = "Leoxx/whowhen_pro"
TEXT_SPLIT = "data/text.jsonl"


def download_text_split():
    """Download data/text.jsonl. One row per run."""
    from huggingface_hub import hf_hub_download
    local = hf_hub_download(REPO, TEXT_SPLIT, repo_type="dataset")
    print("  downloaded", TEXT_SPLIT)
    return pd.read_json(local, lines=True)


def keep_raw_columns(runs):
    """Keep the seven columns listed in s01_raw_record.py."""
    missing = [c for c in COLUMNS if c not in runs.columns]
    if missing:
        print("Unexpected columns:", list(runs.columns), "missing:", missing)
        sys.exit(1)
    return runs[COLUMNS].copy()


def save_raw_runs(runs):
    """Write data/whowhen_pro/downloaded_runs.pkl. Still one row per run."""
    runs.to_pickle(PRO_RAW_RUNS)
    print(f"Saved {len(runs):,} runs, still one row per run, to {PRO_RAW_RUNS}")
    print(runs.framework.value_counts().to_string())


def show_one_log_per_framework(runs):
    """Print the label and the keys of one log per framework."""
    for fw, g in runs.groupby("framework"):
        traj = loadj(g.iloc[0].trajectory)
        kinds = {}
        for e in traj if isinstance(traj, list) else []:
            if isinstance(e, dict):
                kinds.setdefault(str(e.get("kind")), set()).update(e.keys())
        print(f"  {fw:14s} gt={g.iloc[0].ground_truth}  step keys by kind: "
              + "; ".join(f"{k}: {sorted(v)}" for k, v in kinds.items()))


def main():
    # One row per failed run, from data/text.jsonl.
    runs = download_text_split()

    # Keep the seven Hugging Face columns and nothing else.
    runs = keep_raw_columns(runs)
    save_raw_runs(runs)

    # Print one label per framework, so the schema can be checked by eye.
    show_one_log_per_framework(runs)


if __name__ == "__main__":
    main()
