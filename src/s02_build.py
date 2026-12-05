"""Step 2: raw rows -> run table + step table, label alignment, grouped splits,
dataset statistics and figures.

Label alignment. Each framework has its own step coordinates, so each gets an explicit
rule (units_for / gt_coord). check_build.py re-derives every label independently.

    python src/s02_build.py [--heldout fwA fwB]
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (FIG, OUT, RAW, RUNS, STEPS, err_field, err_text, loadj,
                    norm_hash, split_of, step_agent, step_text, words)

def entries_of(traj):
    traj = loadj(traj)
    if isinstance(traj, dict):  # some logs wrap the list
        for k in ("steps", "messages", "history", "trajectory"):
            if isinstance(traj.get(k), list):
                traj = traj[k]
                break
    if not isinstance(traj, list):
        return []
    return [e if isinstance(e, dict) else {"content": e} for e in traj]


# entries that are never a candidate step: the task prompt and the copied final answer
NOT_STEPS = {"user", "system", "task", "human", "final_answer"}


def units_for(framework, entries):
    """Candidate steps of one run: list of (coord, entry), in order of execution.

    coord is the framework's own step coordinate, the same form gt_coord() returns.
    Frameworks number steps differently, so each has an explicit rule (all were
    checked against the raw records, see check_build.py):
      alfagent      step_number (1-based)
      smolagents    position among body entries: 1-based without a planning entry; if the run
                    opens with a planning entry that is step 0 (later re-plans also count)
      magentic-one  (round, position), written "7.1" in the labels
      mathchat      (round, position, agent)
      metagpt       (stage, agent)
      macnet        (k-th distinct agent, k-th step of that agent, agent)
      debate/dylan  one unit per turn: (round, agent)
    """
    body = [e for e in entries if str(e.get("kind", "")).lower() not in NOT_STEPS]
    if framework == "alfagent":
        return [((int(e["step_number"]),), e) for e in body]
    if framework == "smolagents":
        base = 0 if body and body[0].get("kind") == "planning" else 1
        return [((i + base,), e) for i, e in enumerate(body)]
    if framework == "magentic-one":
        return [((int(e["round"]), int(e["position"])), e) for e in body]
    if framework == "mathchat":
        return [((int(e["round"]), int(e["position"]), e["agent_id"]), e) for e in body]
    if framework == "metagpt":
        return [((int(e["stage"]), e["agent_id"]), e) for e in body]
    if framework == "macnet":
        order, seen, out = [], Counter(), []
        for e in body:
            ag = e["agent_id"]
            if ag not in order:
                order.append(ag)
            out.append(((order.index(ag), seen[ag], ag), e))
            seen[ag] += 1
        return out
    if framework in ("debate", "dylan"):
        return [((int(e["round"]), t["agent_id"]), dict(t, kind="turn")) for e in body for t in loadj(e["turns"])]
    # synthetic smoke-test frameworks
    if any("step_number" in e for e in body):
        base = 0 if body[0].get("kind") == "planning" else 1
    else:
        base = 0
    return [((i + base,), e) for i, e in enumerate(body)]


def gt_coord(framework, gt):
    """Label coordinates: (primary, accepted). accepted has >1 entry only when the
    dataset itself lists several equally correct steps (macnet accepted_predictions).
    Returns (None, reason) when there is no single decisive step."""
    if framework in ("debate", "dylan"):
        ags = gt["agents"]
        if len(ags) != 1:
            return None, "several agents jointly at fault"
        c = (int(gt["round"]), ags[0])
        return c, [c]
    if framework == "magentic-one":
        c = tuple(int(x) for x in str(gt["step"]).split("."))
    elif framework == "mathchat":
        c = (int(gt["round"]), int(gt["position"]), gt["agent"])
    elif framework == "metagpt":
        c = (int(gt["stage"]), gt["agent"])
    elif framework == "macnet":
        c = (int(gt["round"]), int(gt["position"]), gt["agent"])
        acc = []
        for p in gt.get("accepted_predictions") or []:
            r, q = str(p["step_coord"]).split(".")
            acc.append((int(r), int(q), p["agent_name"]))
        return c, sorted(set(acc) | {c})
    else:
        c = (int(gt["step"]),)
    return c, [c]


def agent_match(a, b):
    if not a or not b:
        return None
    a, b = a.lower(), b.lower()
    return a == b or a in b or b in a


def group_tasks(queries, k=8, max_df=8, min_share=0.5):
    """Group id per query. Exact duplicates share a group, and so do queries that share
    most of their distinctive k-word shingles (same task, different prompt wrapper).
    Shingles used by more than max_df distinct queries are boilerplate and ignored."""
    toks = {q: re.findall(r"[a-z0-9]+", q.lower()) for q in set(queries)}
    sh = {q: {" ".join(t[i:i + k]) for i in range(max(1, len(t) - k + 1))} for q, t in toks.items()}
    df = Counter(x for v in sh.values() for x in v)
    inv = defaultdict(list)
    own = {}
    for q in sorted(sh):
        own[q] = {x for x in sh[q] if df[x] <= max_df}
        for x in own[q]:
            inv[x].append(q)
    share = Counter()
    for qs in inv.values():
        for i in range(len(qs)):
            for j in range(i + 1, len(qs)):
                share[(qs[i], qs[j])] += 1
    parent = {q: q for q in sh}

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q
    by_norm = {}
    for q in sorted(toks):
        key = " ".join(toks[q])
        parent[find(q)] = find(by_norm.setdefault(key, q))
    for (p, q), n in share.items():
        if n / min(len(own[p]), len(own[q])) >= min_share:
            rp, rq = sorted((find(p), find(q)))
            parent[rq] = rp
    return {q: norm_hash(find(q)) for q in sh}


def step_rows_for(run_id, query, units, label_idx):
    """One dict per step; also used for Who&When (s07) so both datasets get identical columns."""
    T, qw, prev_agent, rows = len(units), words(query), None, []
    for i, (sid, e) in enumerate(units):
        text = step_text(e)
        etext = step_text(e, max_field=350)
        agent = step_agent(e) or "none"
        kind = str(e.get("kind") or e.get("role") or "none")
        sw = words(text)
        rows.append(dict(
            run_id=run_id, idx=i, step_id=".".join(map(str, sid)), T=T, agent=agent, kind=kind,
            text=text, etext=etext, err_field=err_field(e), err_text=err_text(e),
            is_final=int(bool(e.get("is_final_answer"))), has_code=int(bool(e.get("code"))),
            n_chars=len(text), overlap=len(qw & sw) / max(1, len(qw | sw)),
            handoff=int(prev_agent is not None and agent != prev_agent),
            rel_pos=i / (T - 1) if T > 1 else 0.0,
            label=int(i == label_idx)))
        prev_agent = agent
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", nargs="*", default=None,
                    help="frameworks to hold out entirely (default: 3rd and 6th largest)")
    ap.add_argument("--drop", nargs="*", default=[], help="frameworks to leave out of the data altogether")
    ap.add_argument("--half-heldout", nargs="*", default=[],
                    help="frameworks split 50/50 by task group: one half goes to train, the other to heldout_fw")
    a = ap.parse_args()

    raw = pd.read_pickle(RAW)
    parsed = []
    chosen_drop = Counter()
    for r in raw.itertuples():
        if r.framework in a.drop:
            chosen_drop[f"{r.framework}: framework dropped"] += 1
            continue
        task = loadj(r.task) or {}
        gt = loadj(r.ground_truth) or {}
        if not isinstance(task, dict):
            task = {"query": str(task)}
        parsed.append(dict(run_id=r.id, framework=r.framework, benchmark=r.benchmark,
                           query=str(task.get("query") or ""), entries=entries_of(r.trajectory), gt=gt))
    groups = group_tasks([p["query"] for p in parsed])

    # ---- build tables
    run_rows, step_rows, dropped, align = [], [], Counter(chosen_drop), []
    for p in parsed:
        fw, gt = p["framework"], p["gt"]
        us = units_for(fw, p["entries"])
        ids = [c for c, _ in us]
        primary, accepted = gt_coord(fw, gt)
        if primary is None:
            dropped[f"{fw}: {accepted}"] += 1
            align.append((fw, "joint", None))
            continue
        assert len(set(ids)) == len(ids), f"duplicate step coordinates in {p['run_id']}"
        if any(c not in ids for c in accepted):
            dropped[f"{fw}: label not found"] += 1
            align.append((fw, "missing", None))
            continue
        T = len(us)
        label_idx = ids.index(primary)
        gold = sorted(ids.index(c) for c in accepted)
        gt_agent = gt.get("agent") or (gt.get("agents") or [None])[0]
        align.append((fw, "ok", agent_match(step_agent(us[label_idx][1]), gt_agent)))
        step_rows += step_rows_for(p["run_id"], p["query"], us, label_idx)
        run_rows.append(dict(run_id=p["run_id"], framework=fw, benchmark=p["benchmark"],
                             query=p["query"], T=T, label_idx=label_idx, gold_idx=gold,
                             gt_step=".".join(map(str, primary)), gt_agent=gt_agent, mode=gt.get("mode"),
                             group=groups[p["query"]]))
    al = pd.DataFrame(align, columns=["framework", "status", "match"])
    single = al[al.status != "joint"]
    best = pd.DataFrame({
        "raw_runs": al.groupby("framework").size(),
        "joint_fault": al.status.eq("joint").groupby(al.framework).sum(),
        "label_valid": single.status.eq("ok").groupby(single.framework).mean(),
        "agent_match": single.match.astype("float").groupby(single.framework).mean(),
        "agent_checked": single.match.notna().groupby(single.framework).sum()})
    print("\nLabel alignment (explicit rule per framework):")
    print(best.to_string())
    best.to_csv(OUT / "label_alignment.csv")
    runs = pd.DataFrame(run_rows).set_index("run_id")
    steps = pd.DataFrame(step_rows)
    print(f"\nKept {len(runs):,} runs / {len(steps):,} steps. Dropped: {dict(dropped)}")

    # ---- splits: hold out two frameworks, then grouped 70/15/15 by task
    fw_counts = runs.framework.value_counts()
    if a.heldout is None:
        order = list(fw_counts.index)
        heldout = [order[i] for i in (2, 5) if i < len(order)]
    else:
        heldout = a.heldout
    half = set(a.half_heldout)
    runs["split"] = [("heldout_fw" if fw in heldout else
                      ({"train": "heldout_fw", "val": "train"}[split_of("half" + g, 0.5, 0.5)] if fw in half else split_of(g)))
                     for fw, g in zip(runs.framework, runs.group)]
    if half:
        heldout = sorted(set(heldout) | half)
        hh = runs[runs.framework.isin(half)]
        assert not set(hh[hh.split == "heldout_fw"].group) & set(runs[runs.split == "train"].group), \
            "a task of the held-out half also appears in train"
    (OUT / "build_config.json").write_text(json.dumps({"dropped_frameworks": a.drop, "half_heldout": sorted(half),
                                                       "heldout_frameworks": heldout}, indent=1))
    steps = steps.merge(runs[["split", "framework", "group"]], left_on="run_id", right_index=True)
    train_groups = set(runs.loc[runs.split == "train", "group"])
    ho = runs[runs.split == "heldout_fw"]
    overlap = ho.group.isin(train_groups).mean() if len(ho) else 0.0
    leak = {s: runs.loc[runs.split == s, "group"].isin(train_groups).sum() for s in ("val", "test")}
    assert leak["val"] == 0 and leak["test"] == 0, "group leakage between splits"

    runs.to_pickle(RUNS)
    steps.to_pickle(STEPS)

    # ---- statistics
    sib = runs.groupby("group").size()
    lines = ["# Dataset statistics (Who&When Pro, text split)\n",
             f"- Raw rows: {len(raw):,}; usable runs: {len(runs):,}; steps: {len(steps):,}",
             f"- Runs dropped: {sum(dropped.values())} {dict(dropped)}",
             f"- Runs where the dataset accepts more than one step: {(runs.gold_idx.map(len) > 1).sum()}",
             f"- Frameworks ({runs.framework.nunique()}): " + ", ".join(f"{k} ({v})" for k, v in fw_counts.items()),
             f"- Benchmarks: {runs.benchmark.nunique()}",
             f"- Error modes: {runs['mode'].nunique()} distinct codes",
             f"- Steps per run: median {runs['T'].median():.0f}, mean {runs['T'].mean():.1f}, "
             f"90th pct {runs['T'].quantile(.9):.0f}, max {runs['T'].max()}",
             f"- Decisive step relative position: median {(runs.label_idx / (runs['T'] - 1).clip(lower=1)).median():.2f}",
             f"- Task groups: {len(sib):,}; runs per group: median {sib.median():.0f}, max {sib.max()} "
             f"(groups with >1 run: {(sib > 1).mean():.0%}) -> why the split is grouped",
             f"- Held-out frameworks: {heldout}" + (f" (split 50/50 by task with train: {sorted(half)})" if half else "")
             + f"; {overlap:.0%} of held-out runs share a task with training",
             f"- Frameworks dropped by choice: {a.drop or 'none'}",
             "- Split sizes (runs): " + ", ".join(f"{k} {v:,}" for k, v in runs.split.value_counts().items()),
             f"- Expected accuracy of a uniform random guess (test): "
             f"{(1 / runs.loc[runs.split == 'test', 'T']).mean():.3f}",
             "\n## Label alignment per framework\n",
             best.round(3).to_markdown(),
             "\n## Runs by framework and split\n",
             pd.crosstab(runs.framework, runs.split).to_markdown(),
             "\n## Error modes (top 20)\n",
             runs["mode"].value_counts().head(20).to_frame("runs").to_markdown()]
    (OUT / "data_stats.md").write_text("\n".join(lines))
    print("\n".join(lines[:14]))

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].hist(runs["T"].clip(upper=runs["T"].quantile(.99)), bins=40, color="#4C78A8")
    ax[0].set(title="Steps per failed run", xlabel="steps (T)", ylabel="runs")
    relpos = runs.label_idx / (runs["T"] - 1).clip(lower=1)
    ax[1].hist(relpos, bins=20, range=(0, 1), color="#F58518")
    ax[1].set(title="Where the decisive step falls", xlabel="relative position (0 = first, 1 = last)", ylabel="runs")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_data.png", dpi=160)

    # one processed example for the progress report
    ex_id = runs[(runs["T"] >= 5) & (runs["T"] <= 9)].index[:1]
    if len(ex_id):
        ex = steps[steps.run_id == ex_id[0]].sort_values("idx")
        ex = ex.assign(text=ex.text.str.replace("\n", " ").str.slice(0, 90))
        (OUT / "example_run.md").write_text(
            f"Run {ex_id[0]} ({runs.loc[ex_id[0], 'framework']}, {runs.loc[ex_id[0], 'benchmark']})\n\n"
            + ex[["idx", "step_id", "agent", "kind", "err_field", "err_text", "rel_pos", "label", "text"]]
            .round(2).to_markdown(index=False))
    print(f"\nWrote {OUT / 'data_stats.md'}, {FIG / 'fig1_data.png'}, {OUT / 'example_run.md'}")


if __name__ == "__main__":
    main()
