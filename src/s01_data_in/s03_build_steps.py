"""Step 1. Raw table → Native tables.

Reads: data/whowhen_pro/downloaded_runs.pkl.
Writes: data/whowhen_pro/runs.pkl and steps.pkl.
The numbering rules are in helpers/s01_data_in_build_steps.py. is_injected is not copied onto the Native step row.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse

import pandas as pd

from helpers.s01_data_in_build_steps import (
    assign_splits, group_tasks, label_each_run, load_downloaded_runs, save_model_tables, unpack_runs)
from helpers.s01_data_in_display import (
    report_label_alignment, write_dataset_stats, write_example_run, write_length_figure)
from shared_paths import DATA_IN_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", nargs="*", default=None,
                    help="frameworks to hold out entirely (default: 3rd and 6th largest)")
    ap.add_argument("--drop", nargs="*", default=[], help="frameworks to leave out of the data altogether")
    ap.add_argument("--half-heldout", nargs="*", default=[],
                    help="frameworks split 50/50 by task group: one half goes to train, the other to heldout_framework")
    a = ap.parse_args()

    # data/whowhen_pro/downloaded_runs.pkl. Still one row per run.
    raw = load_downloaded_runs()

    # Read the question, the log, and the label. Skip frameworks we chose to leave out.
    parsed, dropped = unpack_runs(raw, a.drop)

    # Near-copy questions share a group, so they stay in the same split.
    groups = group_tasks([p["query"] for p in parsed])

    # One row per step. label is 1 on the decisive error step.
    run_rows, step_rows, dropped, align = label_each_run(parsed, groups, dropped)
    alignment = report_label_alignment(align)
    runs = pd.DataFrame(run_rows).set_index("run_id")
    steps = pd.DataFrame(step_rows)
    print(f"\nKept {len(runs):,} runs / {len(steps):,} steps. Dropped: {dict(dropped)}")

    # train / validation / test by task. A held-out half of a framework never shares a task with train.
    runs, steps, heldout, half, overlap = assign_splits(runs, steps, a.heldout, a.half_heldout, a.drop)
    save_model_tables(runs, steps)

    # Summaries only. These files do not change runs.pkl or steps.pkl.
    write_dataset_stats(raw, runs, steps, dropped, alignment, heldout, half, overlap, a.drop)
    write_length_figure(runs)
    write_example_run(runs, steps)
    print(f"\nWrote {DATA_IN_DIR / 'dataset_stats.md'}, {DATA_IN_DIR / 'run_lengths.png'}, {DATA_IN_DIR / 'example_run.md'}")


if __name__ == "__main__":
    main()
