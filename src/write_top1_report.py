"""Top-1 report. Does not fit anything.

Reads saved scores. Writes outputs/<stage>/results.md, the csv, and the figures.
The guess is the step with the highest score. Top-1 is whether that step is the labeled one.

validation        for choosing models. This is the table entire_pipeline.py writes.
test              quote this
heldout_framework half of magentic-one, one agent system in Who&When Pro. Not a second dataset.
who_and_when      human-label experiment. Needs src/experiment_who_and_when/run.py --stage score first.

The intervals, paired tests, and figures are built in helpers/s04_display_report.py.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse

import pandas as pd

from helpers.s04_display_report import (
    breakdowns, load_predictions, paired_comparisons, save_figures, score_models, write_report)
from shared_paths import PRO_RUNS, WHO_RUNS, report_dir

# The order of the table. A name here is skipped when that model wrote no predictions.
LADDER = [("random", "heuristic"), ("first_step", "heuristic"), ("last_step", "heuristic"),
          ("first_error", "heuristic"), ("position_prior", "heuristic"),
          ("logreg", "per-step features"), ("gbdt_pointwise", "per-step features"),
          ("lightgbm_rank", "per-step features"), ("tfidf_step", "per-step text"),
          ("per_step_mlp", "one step at a time"), ("hierarchical_transformer", "whole run")]
LABEL = {"random": "Random step", "first_step": "First step", "last_step": "Last step",
         "first_error": "First tool error", "position_prior": "Positional prior",
         "logreg": "Logistic regression", "gbdt_pointwise": "GBDT (pointwise)",
         "lightgbm_rank": "LightGBM LambdaRank", "tfidf_step": "TF-IDF",
         "per_step_mlp": "Per-step MLP", "hierarchical_transformer": "Hierarchical transformer"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    a = ap.parse_args()

    # Pro splits come from runs.pkl. who_and_when comes from the experiment tables.
    if a.split == "who_and_when":
        runs = pd.read_pickle(WHO_RUNS)
    else:
        runs = pd.read_pickle(PRO_RUNS)
    runs = runs[runs.split == a.split]

    # outputs/03_fit/scores/<split>/<model>.pkl
    preds = load_predictions(a.split)
    if not preds:
        raise SystemExit(f"no predictions for split {a.split}")

    # One guess per run: the step with the highest score. Accuracy is how often it is label_idx.
    res, per_run, allres = score_models(preds, runs, LADDER, LABEL)
    res.to_csv(report_dir(a.split) / "results.csv", index=False)

    # Same runs, two models at a time.
    tests = paired_comparisons(per_run, runs, LABEL)
    # By framework, by run length, and how far a wrong guess sits from the label.
    by_framework, by_length, symptoms = breakdowns(preds, per_run, runs, LABEL)
    save_figures(res, by_length, per_run, a.split, len(runs))
    write_report(res, tests, by_framework, by_length, symptoms, runs, a.split, allres)


if __name__ == "__main__":
    main()
