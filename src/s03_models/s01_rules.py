"""Step 3. Five scores. Not trained.

Reads: Who&When Pro Native runs.pkl and steps.pkl.
Uses: idx, rel_pos, err_field, err_text.
Writes: outputs/03_fit/scores/<split>/ for random, first_step, last_step, first_error, position_prior.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from helpers.s03_models_tables import load_tables, run_scores, save_fitted, save_preds
from shared_paths import EVAL_SPLITS


def earliest_error_score(steps):
    """Earliest error step scores highest. A run with no error text falls back to the last step."""
    run_has_error = (
        steps.groupby("run_id")["err_field"].transform("max")
        + steps.groupby("run_id")["err_text"].transform("max")
    )
    this_step_is_error = ((steps["err_field"] + steps["err_text"]) > 0).astype(float)
    earliest_error = this_step_is_error * 1e6 - steps["idx"]
    last_step = steps["idx"].astype(float)
    return np.where(run_has_error > 0, earliest_error, last_step)


def position_prior_score(steps, position_density):
    bin_index = np.clip((steps["rel_pos"] * 10).astype(int), 0, 9)
    return position_density[bin_index]


def heuristic_scores(steps, position_density):
    scored = steps.copy()
    scored["random"] = 0.0
    scored["last_step"] = scored["idx"].astype(float)
    scored["first_step"] = -scored["idx"].astype(float)
    scored["first_error"] = earliest_error_score(scored)
    scored["position_prior"] = position_prior_score(scored, position_density)

    scores = {}
    for name in ["random", "last_step", "first_step", "first_error", "position_prior"]:
        scores[name] = run_scores(scored, name)
    return scores


def where_the_answer_sits(train_runs):
    """Share of the way through a training run, from 0 to 1, in 10 bins."""
    relative_position = train_runs.label_idx / (train_runs["T"] - 1).clip(lower=1)
    counts, _edges = np.histogram(relative_position.to_numpy(), bins=10, range=(0, 1))
    return counts / counts.sum()


def main():
    # Native runs and steps, split into train / validation / test / heldout.
    steps_by_split, runs_by_split = load_tables()
    position_density = where_the_answer_sits(runs_by_split["train"])
    # Score validation, test, and heldout. Nothing is fit. The histogram uses train only.
    for split_name in EVAL_SPLITS:
        steps = steps_by_split[split_name].copy()
        if steps.empty:
            continue
        for name, scores in heuristic_scores(steps, position_density).items():
            save_preds(name, split_name, scores)
    save_fitted({"position_density": position_density})


if __name__ == "__main__":
    main()
