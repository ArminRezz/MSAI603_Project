"""Sheets for the team to fill in by hand (train/val runs only).

  outputs/review/hand_check_30.csv      is the labelled step really the decisive error?
  outputs/review/error_analysis_50.csv  sort wrong transformer predictions by cause
"""
import numpy as np
import pandas as pd

from common import OUT, PRED, RAW, gold_steps, load_runs_steps

R = OUT / "review"
R.mkdir(exist_ok=True)
runs, steps = load_runs_steps()
runs = runs[runs.split.isin(["train", "val"])]
steps = steps[steps.run_id.isin(runs.index)]
txt = {(r, i): t for r, i, t in zip(steps.run_id, steps.idx, steps.text)}
who = {(r, i): f"{a} / {k}" for r, i, a, k in zip(steps.run_id, steps.idx, steps.agent, steps.kind)}
raw = pd.read_pickle(RAW).set_index("id")
cut = lambda s, n: " ".join(str(s).split())[:n]  # noqa: E731


def row(rid):
    r, L = runs.loc[rid], int(runs.loc[rid, "label_idx"])
    return dict(run_id=rid, framework=r.framework, benchmark=r.benchmark, error_mode=r["mode"], steps=r["T"],
                task=cut(r.query if isinstance(r.query, str) else r["query"], 400), raw_label=raw.loc[rid, "ground_truth"],
                label_position=f"{L + 1} of {r['T']}", step_before=cut(txt.get((rid, L - 1), "(none)"), 500),
                labelled_step=cut(txt[(rid, L)], 900), step_after=cut(txt.get((rid, L + 1), "(none)"), 500))


# 30 runs: two per framework, the rest in proportion to size
rng = np.random.default_rng(603)
pick = []
for fw, g in runs.groupby("framework"):
    pick += list(rng.choice(g.index, 2, replace=False))
rest = runs.index.difference(pick)
pick += list(rng.choice(rest, 30 - len(pick), replace=False))
hc = pd.DataFrame([row(x) for x in pick]).assign(checked_by="", label_correct_yes_no_unsure="", looks_unnatural_yes_no="", notes="")
hc.to_csv(R / "hand_check_30.csv", index=False)

# 50 wrong validation predictions of the main transformer (seed 0)
p = pd.read_pickle(PRED / "transformer_s0__val.pkl")
wrong = []
for rid, r in runs[runs.split == "val"].iterrows():
    top = int(np.argmax(p[rid]))
    if top not in gold_steps(r):
        wrong.append((rid, top))
sel = [wrong[i] for i in rng.choice(len(wrong), 50, replace=False)]
out = []
for rid, top in sel:
    d = row(rid)
    d.update(predicted_position=f"{top + 1} of {d['steps']}", offset=top - int(runs.loc[rid, "label_idx"]),
             predicted_by=who[(rid, top)], predicted_step=cut(txt[(rid, top)], 900), category="", reviewed_by="", notes="")
    out.append(d)
pd.DataFrame(out).to_csv(R / "error_analysis_50.csv", index=False)
print(f"hand check: {len(hc)} runs, {hc.framework.value_counts().to_dict()}")
print(f"error analysis: 50 of {len(wrong)} wrong; offsets: one after {sum(o['offset'] == 1 for o in out)}, "
      f"later {sum(o['offset'] > 1 for o in out)}, before {sum(o['offset'] < 0 for o in out)}")
