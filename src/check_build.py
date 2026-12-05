"""Independent check of s02_build.py output against the raw file (real data only).

Shares no parsing code with the builder. Where the dataset records which step was
injected (is_injected / phase), that flag must agree with the label. The flags are used
only here, never as model input.

    python src/check_build.py
"""
import itertools
import json
import random
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from common import OUT, RAW, RUNS, STEPS, rank_stats

LEAK_MIN_STEPS, LEAK_RATE = 20, 0.90

J = lambda x: json.loads(x) if isinstance(x, str) else x  # noqa: E731
raw = pd.read_pickle(RAW).set_index("id")
runs, steps = pd.read_pickle(RUNS), pd.read_pickle(STEPS)
by_run = {k: g.sort_values("idx") for k, g in steps.groupby("run_id")}
fail, seen = [], defaultdict(Counter)


def expect(ok, fw, what, rid=None):
    seen[fw][what + (" OK" if ok else " FAIL")] += 1
    if not ok:
        fail.append((fw, what, rid))


# 1. every label, re-derived from the raw record
for rid, r in runs.iterrows():
    fw, gt, t = r.framework, J(raw.loc[rid, "ground_truth"]), J(raw.loc[rid, "trajectory"])
    g = by_run[rid]
    if fw in ("debate", "dylan"):
        ent = [x for e in t if e.get("kind") == "round" for x in J(e["turns"])]
        want = [i for i, e in enumerate(ent) if e["is_injected"]]
    elif fw in ("macnet", "mathchat", "metagpt"):
        ent = [e for e in t if "agent_id" in e]
        want = [i for i, e in enumerate(ent) if e["is_injected"]]
    elif fw == "magentic-one":
        ent = [e for e in t if e.get("kind") == "agent"]
        want = [i for i, e in enumerate(ent) if f'{e["round"]}.{e["position"]}' == gt["step"]]
        ph = [i for i, e in enumerate(ent) if "injected" in e["phase"]]
        expect(ph == want, fw, "label == phase flag", rid)
        expect(ent[want[0]]["agent"] == gt["agent"], fw, "agent name", rid)
    elif fw == "alfagent":
        ent = t[1:]
        want = [i for i, e in enumerate(ent) if e["step_number"] == gt["step"]]
    else:  # smolagents
        ent = t[1:]
        k = int(gt["step"])
        want = [k] if any(e["kind"] == "planning" for e in ent) else [k - 1]
        expect(0 <= want[0] < len(ent) and (k > 0 or ent[want[0]]["kind"] == "planning"), fw, "label in range", rid)
    expect(want == [r.label_idx], fw, "label == independent label", rid)
    expect(len(ent) == r["T"] == len(g) and list(g.idx) == list(range(len(g))), fw, "step count/order", rid)
    expect(g.label.sum() == 1 and g.label.to_numpy()[r.label_idx] == 1, fw, "one label row", rid)
    expect(r.label_idx in r.gold_idx, fw, "label in accepted", rid)
    # the builder's text for the labelled step really comes from that raw entry
    e = ent[want[0]]
    body = next((str(e[c]) for c in ("output", "plan", "reasoning", "action", "observation") if e.get(c)), "")
    expect(body.strip()[:200] in g.text.iloc[r.label_idx], fw, "text from labelled entry", rid)
    if len(r.gold_idx) > 1:
        want2 = sorted([i for i, e in enumerate(ent) if e["agent_id"] == gt["agent"]])
        expect(fw == "macnet" and want2 == list(r.gold_idx), fw, "accepted steps", rid)

# 2. raw runs missing from the build are exactly the joint-fault ones
cfg = json.loads((OUT / "build_config.json").read_text())
joint = {i for i, x in raw.ground_truth.items() if len(J(x).get("agents") or [1]) != 1}
chosen = set(raw.index[raw.framework.isin(cfg["dropped_frameworks"])])
expect(set(raw.index) - set(runs.index) == joint | chosen, "ALL", "dropped == joint-fault runs + dropped frameworks")
for fw in cfg["half_heldout"]:
    h = runs[runs.framework == fw]
    expect(set(h.split) == {"train", "heldout_fw"} and abs((h.split == "train").mean() - 0.5) < 0.1, fw, "split about 50/50")
    expect(not set(h[h.split == "heldout_fw"].group) & set(runs[runs.split == "train"].group), fw, "held-out half shares no task with train")

# 3. no bookkeeping key reaches the text the models see
bad = r"\[(?:is_injected|is_replayed|is_live|injection_via|phase|ledger|stage|round|position|agent_id|role)\] "
for c in ("text", "etext"):
    expect(not steps[c].str.contains(bad, regex=True).any(), "ALL", f"no bookkeeping tags in {c}")
expect((steps.text.str.len() > 0).mean() > 0.99, "ALL", "steps have text")
expect(not (set(steps.columns) & {"is_injected", "phase"}), "ALL", "no flag columns")

# 3b. could a kind or agent value give the label away? share of steps with it that are the labelled step
leak = []
for col in ("kind", "agent"):
    for scope, d in [("ALL", steps)] + list(steps.groupby("framework")):
        g = d.groupby(col).label.agg(["size", "mean"])
        leak += [(scope, col, v, int(n), m) for v, n, m in zip(g.index, g["size"], g["mean"])]
leak = pd.DataFrame(leak, columns=["scope", "column", "value", "steps", "label_rate"])
leak.to_csv(OUT / "leak_check_values.csv", index=False)
flagged = leak[(leak.steps >= LEAK_MIN_STEPS) & (leak.label_rate >= LEAK_RATE)]
print(f"leak check: {len(leak)} kind/agent values; flagged (>= {LEAK_MIN_STEPS} steps, >= {LEAK_RATE:.0%} labelled): {len(flagged)}")
print("highest label rates among frequent values:")
print(leak[leak.steps >= LEAK_MIN_STEPS].sort_values("label_rate", ascending=False).head(12).round(3).to_string(index=False))
for r in flagged.itertuples():
    print(f"LEAK FLAG: {r.scope} {r.column}={r.value!r}: {r.label_rate:.0%} of {r.steps} steps are the labelled step - inspect by hand")

# 4. splits: exact and near-duplicate tasks never cross train/val/test
core = runs[runs.split.isin(["train", "val", "test"])]
expect((core.groupby("group").split.nunique() == 1).all(), "ALL", "no group crosses splits")
norm = core["query"].map(lambda q: " ".join(re.findall(r"[a-z0-9]+", q.lower())))
expect((core.groupby(norm).split.nunique() == 1).all(), "ALL", "no identical query crosses splits")
sp, ws = {}, {}
for q, s in zip(norm, core.split):
    sp[q] = s
    w = q.split()
    ws[q] = {" ".join(w[i:i + 12]) for i in range(len(w) - 11)}
df = Counter(x for v in ws.values() for x in v)
own = {q: {x for x in v if df[x] <= 5} for q, v in ws.items()}
inv = defaultdict(list)
for q, v in own.items():
    for x in v:
        inv[x].append(q)
pairs = Counter(p for qs in inv.values() for p in itertools.combinations(sorted(qs), 2))
cross = [p for p, n in pairs.items() if sp[p[0]] != sp[p[1]] and n / min(len(own[p[0]]), len(own[p[1]])) > 0.6]
expect(not cross, "ALL", "no near-duplicate query crosses splits")
for p in cross[:5]:
    print("cross-split near-duplicate:", p[0][:120], "|||", p[1][:120])

# 5. metric code against brute force over random tie-breaking
rng = random.Random(0)
worst = 0.0
for _ in range(60):
    n = rng.randint(1, 6)
    sc = [rng.randint(0, 2) for _ in range(n)]
    gold = rng.sample(range(n), rng.randint(1, min(2, n)))
    acc = []
    for perm in itertools.permutations(range(n)):
        order = sorted(perm, key=lambda i: -sc[i])   # stable sort: perm breaks ties
        rk = min(order.index(x) for x in gold) + 1
        acc.append((rk <= 1, rk <= 3, 1 / rk, min(abs(order[0] - x) for x in gold) <= 1))
    a = np.mean(np.array(acc, float), 0)
    t1, t3, w1, rr = rank_stats(sc, gold)
    worst = max(worst, np.abs(a - [t1, t3, rr, w1]).max())
expect(worst < 1e-9, "ALL", "metrics match brute force")

for fw, c in sorted(seen.items()):
    print(f"{fw:14s}", dict(c))
print("largest task group:", runs.groupby("group").size().max(), "runs; groups:", runs.group.nunique())
if fail:
    raise SystemExit(f"CHECK FAILED: {len(fail)} problems, e.g. {fail[:5]}")
print("ALL CHECKS PASSED")
