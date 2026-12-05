"""Population stability index (PSI) of every split against the training data.

    python src/x04_psi.py        -> outputs/psi.csv, outputs/psi.md

PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%), with "expected" = train.
Continuous variables use train deciles; variables with at most 10 distinct values use their values as bins.
Usual reading: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift.

Variables: the step features the feature models use, run length and decisive-step position (one value per run),
and the step scores of the saved feature models (s03). No model is fitted here.
"""
import pickle

import numpy as np
import pandas as pd

from common import MODELS, NAT_RUNS, NAT_STEPS, OUT, load_runs_steps
from s03_baselines import build_features

EPS = 1e-4
SPLITS = ["val", "test", "heldout_fw", "natural"]
STEP_VARS = ["rel_pos", "idx", "log_T", "is_first", "is_last", "log_chars", "err_field", "err_text", "is_final",
             "has_code", "handoff", "overlap"]


def psi(expected, actual):
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    values = np.unique(expected)
    if len(values) <= 10:
        e = np.array([(expected == v).mean() for v in values] + [0.0])
        a = np.array([(actual == v).mean() for v in values] + [(~np.isin(actual, values)).mean()])
    else:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def level(v):
    return "stable" if v < 0.10 else ("moderate" if v < 0.25 else "major")


def main():
    runs, steps = load_runs_steps()
    runs = pd.concat([runs, pd.read_pickle(NAT_RUNS)])
    steps = pd.concat([steps, pd.read_pickle(NAT_STEPS)]).sort_values(["run_id", "idx"]).reset_index(drop=True)
    runs["label_rel_pos"] = runs.label_idx / (runs["T"] - 1).clip(lower=1)

    with open(MODELS / "feature_models.pkl", "rb") as f:
        m = pickle.load(f)
    X = build_features(steps, m["agent_vocab"], m["kind_vocab"])
    tree = m["tree"].predict(X) if m["tree_name"] == "lightgbm_rank" else m["tree"].predict_proba(X)[:, 1]
    scores = {"score: logistic regression": m["logreg"].decision_function(m["scaler"].transform(X)),
              f"score: {m['tree_name']}": tree,
              "score: TF-IDF": m["tfidf_lr"].decision_function(m["tfidf"].transform(steps.text))}

    rows = []
    tr_s, tr_r = (steps.split == "train").to_numpy(), (runs.split == "train").to_numpy()
    groups = [("step feature", v, X[v].to_numpy(), steps.split.to_numpy()) for v in STEP_VARS]
    groups += [("run", "steps per run (T)", runs["T"].to_numpy(), runs.split.to_numpy()),
               ("run", "decisive-step position (label)", runs.label_rel_pos.to_numpy(), runs.split.to_numpy())]
    groups += [("model score", k, v, steps.split.to_numpy()) for k, v in scores.items()]
    for kind, name, values, split in groups:
        base = values[tr_s if len(values) == len(steps) else tr_r]
        row = dict(kind=kind, variable=name)
        for s in SPLITS:
            row[s] = psi(base, values[split == s])
        row["all non-train"] = psi(base, values[split != "train"])
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "psi.csv", index=False)

    show = res.copy()
    for c in SPLITS + ["all non-train"]:
        show[c] = [f"{v:.3f} ({level(v)})" for v in res[c]]
    counts = {s: f"{(steps.split == s).sum():,} steps / {(runs.split == s).sum():,} runs" for s in ["train"] + SPLITS}
    text = ["# Population stability index against the training data\n",
            "PSI < 0.10 stable, 0.10-0.25 moderate, > 0.25 major shift. Bins: train deciles, or values if at most 10.\n",
            "Populations: " + "; ".join(f"{k} {v}" for k, v in counts.items()) + "\n",
            show.to_markdown(index=False)]
    (OUT / "psi.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
