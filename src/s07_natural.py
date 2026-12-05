"""Step 7: Who&When natural failures, an external test set. NEVER used for training or tuning.

    python src/s07_natural.py --stage build      download, parse, check step numbering
    python src/s07_natural.py --stage embed      sentence embeddings
    python src/s07_natural.py --stage features   predictions of the saved heuristics / feature models
    python src/s07_natural.py --stage neural     predictions of the saved MLP / transformer checkpoints

The stages are separate processes because LightGBM and PyTorch crash together on macOS. They need the
models saved by s03 and s05. They only SAVE predictions (outputs/preds/*__natural.pkl); scoring is
`s06_report.py --split natural`, once, at the end.

Data: Kevin355/Who_and_When, two subsets. Fields checked against real records:
  both                  history (list of messages), question, mistake_agent, mistake_step (string)
  Hand-Crafted          message = {role, content}; role like "Orchestrator (-> WebSurfer)"; entry 0 is the human prompt
  Algorithm-Generated   message = {name, role, content}; `name` is the agent; entry 0 is already an agent's step
mistake_step counts from 0 over the whole history (verified below by matching agents).
"""
import argparse
import re

import numpy as np
import pandas as pd

from common import (MODELS, NAT_EMB, NAT_RUNS, NAT_STEPS, RUNS, embed_text, load_runs_steps, pick_device, save_preds)

REPO = "Kevin355/Who_and_When"
REV = "59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c"     # pinned dataset version
SUBSETS = {"Hand-Crafted": "ww_handcrafted", "Algorithm-Generated": "ww_algorithm"}


def agent_of(m):
    return str(m.get("name") or m.get("role") or "none")


def base(agent):
    """'Orchestrator (-> WebSurfer)' -> 'orchestrator'"""
    return re.sub(r"\s*\(.*", "", str(agent)).strip().lower()


def build():
    from huggingface_hub import hf_hub_download
    from s02_build import group_tasks, step_rows_for
    run_rows, step_rows, align = [], [], []
    for sub, fw in SUBSETS.items():
        df = pd.read_parquet(hf_hub_download(REPO, f"{sub}.parquet", repo_type="dataset", revision=REV))
        for k, r in enumerate(df.itertuples()):
            hist = [dict(m) for m in r.history]
            step = int(r.mistake_step)
            ok = {o: 0 <= step + o < len(hist) and base(agent_of(hist[step + o])) == base(r.mistake_agent)
                  for o in (-2, -1, 0, 1, 2)}
            in_range = 0 <= step < len(hist)
            align.append(dict(subset=fw, in_range=in_range, **{f"match{o:+d}": v for o, v in ok.items()}))
            if not in_range:
                continue
            # the human prompt is not a step; numbering then shifts, the labelled entry does not
            skip = int(agent_of(hist[0]).lower() == "human")
            assert step >= skip
            # text goes under "output" as for the other multi-agent frameworks, so error words are found in it.
            # kind "agent" is what magentic-one uses; it and most agent names were never seen in training.
            units = [((i,), {"kind": "agent", "agent": base(agent_of(m)) if sub == "Hand-Crafted" else agent_of(m),
                             "output": m.get("content") or ""}) for i, m in enumerate(hist)][skip:]
            rid, li = f"{fw}_{k:03d}", step - skip
            step_rows += step_rows_for(rid, r.question, units, li)
            run_rows.append(dict(run_id=rid, framework=fw, benchmark="who_and_when", query=r.question, T=len(units),
                                 label_idx=li, gold_idx=[li], gt_step=str(step), gt_agent=r.mistake_agent, mode=None,
                                 agent_match=ok[0], split="natural"))
    al = pd.DataFrame(align)
    print("Step numbering check: share of runs whose labelled agent acts at mistake_step + offset")
    print(al.drop(columns="in_range").groupby("subset").mean().round(3).to_string())
    print("labels outside the history (run dropped):", (~al.in_range).groupby(al.subset).sum().to_dict())
    rate = al.filter(like="match").mean()
    assert rate.idxmax() == "match+0" and rate["match+0"] > 0.9, "step numbering is not 0-based over the whole history"
    runs, steps = pd.DataFrame(run_rows).set_index("run_id"), pd.DataFrame(step_rows)

    # task groups, and whether a task (or a near-copy) was also in train/val
    pro = pd.read_pickle(RUNS)
    grp = group_tasks(runs["query"].tolist() + pro["query"].tolist())
    runs["group"] = runs["query"].map(grp)
    seen = {s: set(pro[pro.split == s]["query"].map(grp)) for s in ("train", "val", "test", "heldout_fw")}
    runs["task_in_train_val"] = runs.group.isin(seen["train"] | seen["val"])
    steps = steps.merge(runs[["split", "framework", "group"]], left_on="run_id", right_index=True)
    assert (steps.groupby("run_id").label.sum() == 1).all()
    ref = load_runs_steps()[1]
    assert set(ref.columns) == set(steps.columns), set(ref.columns) ^ set(steps.columns)
    runs.to_pickle(NAT_RUNS); steps.to_pickle(NAT_STEPS)
    print(f"Saved {len(runs)} runs / {len(steps):,} steps: {runs.framework.value_counts().to_dict()}")
    print("runs kept although the labelled agent differs at the labelled step:", int((~runs.agent_match).sum()))
    print("shares a task with:", {s: int(runs.group.isin(g).sum()) for s, g in seen.items()})
    print("steps per run:", runs.groupby("framework")["T"].describe()[["min", "50%", "max"]].to_dict("index"))


def load():
    runs, steps = pd.read_pickle(NAT_RUNS), pd.read_pickle(NAT_STEPS)
    assert (runs.split == "natural").all()
    return runs, steps.sort_values(["run_id", "idx"]).reset_index(drop=True)


def embed():
    from sentence_transformers import SentenceTransformer
    runs, steps = load()
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(pick_device()))
    kw = dict(batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
    E = enc.encode(embed_text(steps), **kw).astype(np.float16)
    Q = enc.encode(runs["query"].str.slice(0, 3000).tolist(), **kw).astype(np.float16)
    np.savez(NAT_EMB, step_emb=E, step_run=steps.run_id.to_numpy().astype(str), step_idx=steps.idx.to_numpy(),
             task_emb=Q, task_run=runs.index.to_numpy().astype(str))
    print("embedded", E.shape, Q.shape)


def features():
    import pickle
    from common import run_scores
    from s03_baselines import build_features, heuristic_scores
    runs, steps = load()
    with open(MODELS / "feature_models.pkl", "rb") as f:
        m = pickle.load(f)
    for name, p in heuristic_scores(steps, m["position_density"]).items():
        save_preds(name, "natural", p)
    Xn = build_features(steps, m["agent_vocab"], m["kind_vocab"])
    tree = m["tree"].predict(Xn) if m["tree_name"] == "lightgbm_rank" else m["tree"].predict_proba(Xn)[:, 1]
    for name, s in [("logreg", m["logreg"].decision_function(m["scaler"].transform(Xn))), (m["tree_name"], tree),
                    ("tfidf_step", m["tfidf_lr"].decision_function(m["tfidf"].transform(steps.text)))]:
        assert np.isfinite(s).all()
        save_preds(name, "natural", run_scores(steps.assign(s=s), "s"))
    print("saved feature-model predictions for", len(runs), "runs (not scored)")


def neural():
    import s05_neural as N
    runs, steps = load()
    z = np.load(NAT_EMB)
    assert (steps.run_id.to_numpy().astype(str) == z["step_run"]).all() and (steps.idx.to_numpy() == z["step_idx"]).all()
    E, Q = z["step_emb"].astype(np.float32), dict(zip(z["task_run"], z["task_emb"].astype(np.float32)))
    dev = pick_device()
    for f in sorted(MODELS.glob("*_s[0-9].pt")):
        net, c = N.load_model(f, dev)
        # positions beyond the longest training run have untrained embeddings: use the last trained one
        items = list(N.make_items(runs, steps, E, Q, c["agents"], c["kinds"], max_pos=c["max_train_pos"]).values())
        p = N.predict(net, items, dev)
        assert len(p) == len(runs) and all(np.isfinite(v).all() for v in p.values())
        save_preds(f"{c['name']}_s{c['seed']}", "natural", p)
        print("saved", f.stem, "max trained position", c["max_train_pos"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "embed", "features", "neural"])
    {"build": build, "embed": embed, "features": features, "neural": neural}[ap.parse_args().stage]()
