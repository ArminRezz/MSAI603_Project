"""One guess per run: the step with the highest score.

Top-1 is whether that step is the answer. Ties are broken at random, and the expected value is returned.
"""
from math import comb

import numpy as np
import pandas as pd


def rank_stats(scores, gold):
    """Expected top-1, top-3, within-1, and reciprocal rank for one run.

    gold is one step index, or several equally correct ones. The best-ranked one counts.
    """
    scores = np.asarray(scores, dtype=float)
    gold = np.atleast_1d(np.asarray(gold, dtype=int))

    # How many steps beat the best correct step, and how many tie it.
    best_gold_score = scores[gold].max()
    n_better = int((scores > best_gold_score).sum())
    n_tied = int((scores == best_gold_score).sum())
    n_gold_in_tie = int((scores[gold] == best_gold_score).sum())

    # Each possible rank of the first correct step, if the tie is broken at random.
    possible_ranks = np.arange(n_better + 1, n_better + n_tied + 1)
    weights = np.array(
        [comb(n_tied - place, n_gold_in_tie - 1) for place in range(1, n_tied + 1)],
        float,
    )
    weights = weights / comb(n_tied, n_gold_in_tie)

    top1 = float((weights * (possible_ranks <= 1)).sum())
    top3 = float((weights * (possible_ranks <= 3)).sum())
    reciprocal_rank = float((weights / possible_ranks).sum())

    # Within one step of a correct index. This uses the tied highest scores, not the gold tie.
    guessed = np.flatnonzero(scores == scores.max())
    distance = np.abs(guessed[:, None] - gold[None]).min(axis=1)
    within1 = float(np.mean(distance <= 1))
    return top1, top3, within1, reciprocal_rank


def gold_steps(run_row):
    """Step indices that count as correct. Usually just label_idx."""
    accepted = run_row.get("gold_idx")
    if accepted is None:
        return [int(run_row["label_idx"])]
    return [int(step) for step in accepted]


def eval_preds(preds, runs):
    """Score every run. A label past the end of the scores counts as wrong."""
    rows = []
    for run_id, run_row in runs.iterrows():
        if run_id not in preds:
            continue
        scores = preds[run_id]
        gold = [step for step in gold_steps(run_row) if step < len(scores)]
        if not gold:
            rows.append((run_id, 0.0, 0.0, 0.0, 0.0))
            continue
        top1, top3, within1, reciprocal_rank = rank_stats(scores, gold)
        rows.append((run_id, top1, top3, within1, reciprocal_rank))
    columns = ["run_id", "top1", "top3", "within1", "rr"]
    return pd.DataFrame(rows, columns=columns).set_index("run_id")
