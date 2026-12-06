"""Step 2. 52 columns for logistic regression, from a Native step row.

12 step fields, 30 agent columns, 10 kind columns. Vocabularies come from train only.
LightGBM uses the same columns through s03_step_facts.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

SPLITS = ["train", "validation", "test", "heldout_framework"]


def build_features(steps, agent_vocab, kind_vocab):
    # 12 numbers already on the Native step row, then yes/no columns for agent and kind.
    X = pd.DataFrame({
        "rel_pos": steps.rel_pos, "idx": steps.idx, "log_T": np.log1p(steps["T"]),
        "is_first": (steps.idx == 0).astype(int), "is_last": (steps.idx == steps["T"] - 1).astype(int),
        "log_chars": np.log1p(steps.n_chars), "err_field": steps.err_field, "err_text": steps.err_text,
        "is_final": steps.is_final, "has_code": steps.has_code, "handoff": steps.handoff,
        "overlap": steps.overlap,
    }, index=steps.index)
    for a in agent_vocab:
        X[f"agent={a}"] = (steps.agent == a).astype(int)
    for k in kind_vocab:
        X[f"kind={k}"] = (steps.kind == k).astype(int)
    return X.astype(float)


def step_facts(S):
    """Vocab from train only, so validation and test do not leak into the feature list."""
    # The 30 agents and 10 kinds that show up most often in train.
    agent_vocab = S["train"].agent.value_counts().head(30).index.tolist()
    kind_vocab = S["train"].kind.value_counts().head(10).index.tolist()
    X = {s: build_features(S[s], agent_vocab, kind_vocab) for s in SPLITS}
    return X, agent_vocab, kind_vocab
