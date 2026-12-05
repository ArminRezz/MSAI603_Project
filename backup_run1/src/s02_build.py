"""Step 2: raw rows -> run table + step table, label alignment, grouped splits,
dataset statistics and figures.

Label alignment. Frameworks log steps differently (numbered `action` entries,
an unnumbered `planning` entry that the labels call step 0, free-form
multi-agent `message` entries...). For each framework we try several
step-numbering schemes and keep the one under which the ground-truth step
exists most often (and, for multi-agent logs, names the same agent as the
label). The choice is printed and saved so it can be checked by hand.

    python src/s02_build.py [--heldout fwA fwB]
"""
import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (FIG, OUT, RAW, RUNS, STEPS, err_field, err_text, loadj,
                    norm_hash, split_of, step_agent, step_text, words)

LEAD_KINDS = {"user", "system", "task", "human"}
SCHEMES = ["A_stepnum", "C_pos0", "D_pos1", "B_all0", "E_all1"]  # tie-break order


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


def lead_len(entries):
    """Number of leading prompt entries (the task given to the agents)."""
    n = 0
    for e in entries:
        if str(e.get("kind", "")).lower() in LEAD_KINDS and "step_number" not in e:
            n += 1
        else:
            break
    return n


def units_for(entries, scheme):
    """Return list of (step_id, [entries]) under a numbering scheme, or None."""
    L = lead_len(entries)
    body = entries[L:]
    if scheme == "A_stepnum":
        if not any("step_number" in e for e in body):
            return None
        units, by_id = [], {}
        for e in body:
            sn = e.get("step_number")
            try:
                sid = int(sn) if sn is not None else None
            except (TypeError, ValueError):
                sid = None
            if sid is None:
                if not units:
                    sid = 0                      # e.g. initial planning step
                else:
                    units[-1][1].append(e)       # attach to previous step
                    continue
            if sid in by_id:
                by_id[sid][1].append(e)
            else:
                u = (sid, [e])
                by_id[sid] = u
                units.append(u)
        return units
    if scheme == "C_pos0":
        return [(i, [e]) for i, e in enumerate(body)]
    if scheme == "D_pos1":
        return [(i + 1, [e]) for i, e in enumerate(body)]
    if scheme == "B_all0":
        return [(i, [e]) for i, e in enumerate(entries)]
    if scheme == "E_all1":
        return [(i + 1, [e]) for i, e in enumerate(entries)]
    raise ValueError(scheme)


def unit_agent(es):
    for e in es:
        a = step_agent(e)
        if a:
            return a
    return None


def agent_match(a, b):
    if not a or not b:
        return None
    a, b = a.lower(), b.lower()
    return a == b or a in b or b in a


def choose_schemes(parsed):
    """parsed: list of dicts with framework, entries, gt_step, gt_agent."""
    rows = []
    for fw in sorted({p["framework"] for p in parsed}):
        ps = [p for p in parsed if p["framework"] == fw]
        for sc in SCHEMES:
            valid, am_n, am_ok, avail = 0, 0, 0, 0
            for p in ps:
                us = units_for(p["entries"], sc)
                if us is None:
                    continue
                avail += 1
                ids = {sid: es for sid, es in us}
                if p["gt_step"] in ids:
                    valid += 1
                    m = agent_match(unit_agent(ids[p["gt_step"]]), p["gt_agent"])
                    if m is not None:
                        am_n += 1
                        am_ok += int(m)
            n = len(ps)
            rows.append(dict(framework=fw, scheme=sc, runs=n, applicable=avail / n,
                             label_valid=valid / n,
                             agent_match=(am_ok / am_n) if am_n else np.nan, agent_checked=am_n))
    tab = pd.DataFrame(rows)
    tab["score"] = tab.label_valid + 0.5 * tab.agent_match.fillna(0) * (tab.agent_checked > 0)
    tab["order"] = tab.scheme.map({s: i for i, s in enumerate(SCHEMES)})
    best = (tab.sort_values(["framework", "score", "order"], ascending=[True, False, True])
               .groupby("framework").head(1).set_index("framework"))
    # flag ambiguous choices: runner-up scores within 2 points AND would label a different step
    def label_pos(p, sc):
        us = units_for(p["entries"], sc)
        if us is None:
            return None
        ids = [sid for sid, _ in us]
        return ids.index(p["gt_step"]) if p["gt_step"] in ids else None

    warn = []
    for fw, g in tab.groupby("framework"):
        g = g.sort_values(["score", "order"], ascending=[False, True])
        if len(g) < 2 or g.score.iloc[0] - g.score.iloc[1] >= 0.02:
            continue
        ps = [p for p in parsed if p["framework"] == fw]
        s1, s2 = g.scheme.iloc[0], g.scheme.iloc[1]
        differ = np.mean([label_pos(p, s1) != label_pos(p, s2) for p in ps])
        if differ > 0.01:
            warn.append(f"{fw} ({s1} vs {s2}: {differ:.0%} of labels differ)")
    return tab, best, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", nargs="*", default=None,
                    help="frameworks to hold out entirely (default: 3rd and 6th largest)")
    a = ap.parse_args()

    raw = pd.read_pickle(RAW)
    parsed = []
    for r in raw.itertuples():
        task = loadj(r.task) or {}
        gt = loadj(r.ground_truth) or {}
        if not isinstance(task, dict):
            task = {"query": str(task)}
        try:
            gstep = int(gt.get("step"))
        except (TypeError, ValueError):
            gstep = None
        parsed.append(dict(run_id=r.id, framework=r.framework, benchmark=r.benchmark,
                           query=str(task.get("query") or ""), answer=task.get("answer"),
                           entries=entries_of(r.trajectory), gt_step=gstep,
                           gt_agent=gt.get("agent"), mode=gt.get("mode")))

    tab, best, warn = choose_schemes(parsed)
    print("\nLabel alignment (chosen scheme per framework):")
    print(best[["scheme", "runs", "label_valid", "agent_match", "agent_checked"]].to_string())
    if warn:
        print("WARNING: scheme choice is ambiguous for", warn,
              "- open a few records of these frameworks and confirm.")
    tab.drop(columns=["order"]).to_csv(OUT / "label_alignment_all_schemes.csv", index=False)

    # ---- build tables
    run_rows, step_rows, dropped = [], [], Counter()
    for p in parsed:
        sc = best.loc[p["framework"], "scheme"]
        us = units_for(p["entries"], sc) or []
        ids = [sid for sid, _ in us]
        if p["gt_step"] not in ids or not us:
            dropped[p["framework"]] += 1
            continue
        T = len(us)
        label_idx = ids.index(p["gt_step"])
        qw = words(p["query"])
        prev_agent = None
        for i, (sid, es) in enumerate(us):
            text = "\n".join(step_text(e) for e in es)
            etext = "\n".join(step_text(e, max_field=350) for e in es)
            agent = unit_agent(es) or "none"
            kind = str(es[0].get("kind", "none"))
            sw = words(text)
            step_rows.append(dict(
                run_id=p["run_id"], idx=i, step_id=sid, T=T, agent=agent, kind=kind,
                text=text, etext=etext,
                err_field=max(err_field(e) for e in es), err_text=max(err_text(e) for e in es),
                is_final=int(any(bool(e.get("is_final_answer")) for e in es)),
                has_code=int(any(bool(e.get("code")) for e in es)),
                n_chars=len(text), overlap=len(qw & sw) / max(1, len(qw | sw)),
                handoff=int(prev_agent is not None and agent != prev_agent),
                rel_pos=i / (T - 1) if T > 1 else 0.0,
                label=int(i == label_idx)))
            prev_agent = agent
        run_rows.append(dict(run_id=p["run_id"], framework=p["framework"], benchmark=p["benchmark"],
                             query=p["query"], T=T, label_idx=label_idx, gt_step=p["gt_step"],
                             gt_agent=p["gt_agent"], mode=p["mode"], scheme=sc,
                             group=norm_hash(p["query"])))
    runs = pd.DataFrame(run_rows).set_index("run_id")
    steps = pd.DataFrame(step_rows)
    print(f"\nKept {len(runs):,} runs / {len(steps):,} steps. Dropped (label not found): {dict(dropped)}")

    # ---- splits: hold out two frameworks, then grouped 70/15/15 by task
    fw_counts = runs.framework.value_counts()
    if a.heldout is None:
        order = list(fw_counts.index)
        heldout = [order[i] for i in (2, 5) if i < len(order)]
    else:
        heldout = a.heldout
    runs["split"] = [("heldout_fw" if fw in heldout else split_of(g))
                     for fw, g in zip(runs.framework, runs.group)]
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
             f"- Runs dropped because the labelled step was not found: {sum(dropped.values())}",
             f"- Frameworks ({runs.framework.nunique()}): " + ", ".join(f"{k} ({v})" for k, v in fw_counts.items()),
             f"- Benchmarks: {runs.benchmark.nunique()}",
             f"- Error modes: {runs['mode'].nunique()} distinct codes",
             f"- Steps per run: median {runs['T'].median():.0f}, mean {runs['T'].mean():.1f}, "
             f"90th pct {runs['T'].quantile(.9):.0f}, max {runs['T'].max()}",
             f"- Decisive step relative position: median {(runs.label_idx / (runs['T'] - 1).clip(lower=1)).median():.2f}",
             f"- Task groups: {len(sib):,}; runs per group: median {sib.median():.0f}, max {sib.max()} "
             f"(groups with >1 run: {(sib > 1).mean():.0%}) -> why the split is grouped",
             f"- Held-out frameworks: {heldout}; {overlap:.0%} of their runs share a task with training",
             "- Split sizes (runs): " + ", ".join(f"{k} {v:,}" for k, v in runs.split.value_counts().items()),
             f"- Expected accuracy of a uniform random guess (test): "
             f"{(1 / runs.loc[runs.split == 'test', 'T']).mean():.3f}",
             "\n## Label alignment per framework\n",
             best[["scheme", "runs", "label_valid", "agent_match"]].round(3).to_markdown(),
             "\n## Runs by framework and split\n",
             pd.crosstab(runs.framework, runs.split).to_markdown(),
             "\n## Error modes (top 20)\n",
             runs["mode"].value_counts().head(20).to_frame("runs").to_markdown()]
    (OUT / "data_stats.md").write_text("\n".join(lines))
    print("\n".join(lines[:13]))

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
