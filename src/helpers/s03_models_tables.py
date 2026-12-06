"""Load Native rows, and save scores or fitted weights.

Reads: Who&When Pro runs.pkl and steps.pkl.
Writes: outputs/03_fit/scores/<split>/<name>.pkl and data/models/feature_models.pkl.
"""
import json
import pickle

import pandas as pd

from shared_paths import EVAL_SPLITS, FIT_DIR, SAVED_MODELS, PRO_RUNS, PRO_STEPS, scores_dir


def load_runs_steps():
    """Who&When Pro Native tables: runs.pkl and steps.pkl."""
    return pd.read_pickle(PRO_RUNS), pd.read_pickle(PRO_STEPS)


def load_tables():
    """Who&When Pro Native tables, one dataframe per split: train, validation, test, heldout."""
    runs, steps = load_runs_steps()
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    S = {s: steps[steps.split == s] for s in ["train", *EVAL_SPLITS]}
    R = {s: runs[runs.split == s] for s in ["train", *EVAL_SPLITS]}
    return S, R


def run_scores(steps_split, score_col):
    """Group step scores into one array per run, in step order. The guess is the largest value."""
    out = {}
    for rid, g in steps_split.groupby("run_id", sort=False):
        out[rid] = g.sort_values("idx")[score_col].to_numpy()
    return out


def save_preds(name, split, preds):
    folder = scores_dir(split)
    folder.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(preds, folder / f"{name}.pkl")


def save_fitted(update, log_key=None, log_value=None):
    """Add one fitted model to data/models/feature_models.pkl."""
    path = SAVED_MODELS / "feature_models.pkl"
    fitted = pickle.load(open(path, "rb")) if path.exists() else {}
    fitted.update(update)
    with open(path, "wb") as f:
        pickle.dump(fitted, f)
    if log_key is None:
        return
    log_path = FIT_DIR / "baseline_training_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    log[log_key] = log_value
    log_path.write_text(json.dumps(log, indent=1, default=float))
