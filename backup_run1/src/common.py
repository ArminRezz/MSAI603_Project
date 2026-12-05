"""Shared paths, parsing helpers and tie-aware ranking metrics."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
PRED = OUT / "preds"
FIG = OUT / "figures"
for _p in (DATA, OUT, PRED, FIG):
    _p.mkdir(parents=True, exist_ok=True)

RAW = DATA / "raw_text.pkl"      # raw rows of the Who&When Pro text split
RUNS = DATA / "runs.pkl"         # one row per failed run (trajectory)
STEPS = DATA / "steps.pkl"       # one row per step
EMB = DATA / "embeddings.npz"    # frozen sentence embeddings

SEED = 0


# ---------------------------------------------------------------- parsing
def loadj(x):
    """json.loads that tolerates already-parsed values."""
    if x is None or isinstance(x, (dict, list)):
        return x
    try:
        return json.loads(x)
    except Exception:
        return x


def to_text(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return str(v)


# keys that name the acting agent, in priority order
AGENT_KEYS = ["agent", "agent_name", "name", "speaker", "sender", "source", "role"]
# keys never turned into text
SKIP_KEYS = {"kind", "step_number", "observation_images", "images", "image",
             "is_final_answer", "timestamp", "screenshot"}
# text keys in the order they are concatenated (unknown keys follow)
TEXT_ORDER = ["content", "plan", "reasoning", "thought", "action", "code",
              "tool_calls", "tool_call", "tool", "arguments", "observation",
              "output", "result", "error"]
OBS_KEYS = ["observation", "output", "result"]


def step_agent(e):
    for k in AGENT_KEYS:
        v = e.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def step_text(e, max_field=2000):
    parts = []
    keys = [k for k in TEXT_ORDER if k in e] + [k for k in e if k not in TEXT_ORDER]
    for k in keys:
        if k in SKIP_KEYS or k in AGENT_KEYS:
            continue
        t = to_text(e[k]).strip()
        if not t or t in ("null", "[]", "{}", "None"):
            continue
        parts.append(f"[{k}] {t[:max_field]}")
    return "\n".join(parts)


ERR_RE = re.compile(r"(traceback|exception|error:|\berror\b|failed|timed out|"
                    r"timeout|not found|invalid|cannot|unable to)", re.I)


def err_field(e):
    v = e.get("error")
    return int(v not in (None, "", [], {}, False))


def err_text(e):
    obs = " ".join(to_text(e.get(k)) for k in OBS_KEYS if k in e)
    return int(bool(ERR_RE.search(obs[:4000])))


WORD_RE = re.compile(r"[a-z0-9]+")


def words(s):
    return set(WORD_RE.findall(s.lower()))


def norm_hash(s, n=3000):
    s = re.sub(r"\s+", " ", (s or "").strip().lower())[:n]
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def split_of(group, train=0.70, val=0.15):
    u = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if u < train else ("val" if u < train + val else "test")


# ---------------------------------------------------------------- metrics
def rank_stats(scores, gold):
    """Tie-aware expected top-1/top-3/within-1/reciprocal-rank for one run.

    Ties are broken uniformly at random, and the *expected* value is returned,
    so constant scores give exactly the uniform-random baseline.
    """
    s = np.asarray(scores, dtype=float)
    g = s[gold]
    n_gt = int((s > g).sum())
    n_eq = int((s == g).sum())
    pos = np.arange(n_gt + 1, n_gt + n_eq + 1)  # equally likely ranks of gold
    top1 = float(np.mean(pos <= 1))
    top3 = float(np.mean(pos <= 3))
    rr = float(np.mean(1.0 / pos))
    best = np.flatnonzero(s == s.max())
    within1 = float(np.mean(np.abs(best - gold) <= 1))
    return top1, top3, within1, rr


def eval_preds(preds, runs):
    """preds: {run_id: scores}. runs: DataFrame indexed by run_id with label_idx."""
    rows = []
    for rid, r in runs.iterrows():
        if rid not in preds:
            continue
        sc = preds[rid]
        if r.label_idx >= len(sc):   # label outside the model's window
            rows.append((rid, 0.0, 0.0, 0.0, 0.0))
            continue
        rows.append((rid, *rank_stats(sc, int(r.label_idx))))
    return pd.DataFrame(rows, columns=["run_id", "top1", "top3", "within1", "rr"]).set_index("run_id")


def grouped_bootstrap(values, groups, n=1000, seed=SEED):
    """95% CI of the mean, resampling whole task groups."""
    df = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(groups)})
    agg = df.groupby("g")["v"].agg(["sum", "count"])
    s, c = agg["sum"].to_numpy(), agg["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n, len(s)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def save_preds(name, split, preds):
    pd.to_pickle(preds, PRED / f"{name}__{split}.pkl")


def load_runs_steps():
    return pd.read_pickle(RUNS), pd.read_pickle(STEPS)


def run_scores(steps_split, score_col):
    """Collect per-step scores into {run_id: np.array} ordered by step idx."""
    out = {}
    for rid, g in steps_split.groupby("run_id", sort=False):
        out[rid] = g.sort_values("idx")[score_col].to_numpy()
    return out
