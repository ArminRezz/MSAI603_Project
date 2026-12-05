"""Step 6: results table, confidence intervals, significance tests and figures.

    python src/s06_report.py                 # validation split (use this for the progress report)
    python src/s06_report.py --split test    # ONLY once, after model selection is final
    python src/s06_report.py --split heldout_fw
    python src/s06_report.py --split natural      # Who&When, once, at the end (needs s07)

Top-1 intervals: 95% bootstrap resampling whole task groups (1,000 draws).
Seeded models: metrics averaged over seeds per run; McNemar is computed for every seed and all p-values are shown.
"""
import argparse
import datetime as dt
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from common import FIG, OUT, NAT_RUNS, PRED, RUNS, eval_preds, gold_steps, grouped_bootstrap

LADDER = [("random", "heuristic"), ("first_step", "heuristic"), ("last_step", "heuristic"),
          ("first_error", "heuristic"), ("position_prior", "heuristic"),
          ("logreg", "per-step features"), ("gbdt_pointwise", "per-step features"),
          ("lightgbm_rank", "per-step features"), ("tfidf_step", "per-step text"),
          ("mlp_nocontext", "per-step embeddings"), ("transformer", "whole-run context")]
# fair comparison (x00, x03): fit on 85% of train, tuned on the rest; reported in its own table
TAGS = {"short": "short text", "long": "long text", "norm": "style-normalized", "long_nostruct": "long text, no length/position",
        "norm_nostruct": "style-normalized, no length/position"}
MODES = {"full": "Full transformer", "masked": "Masked transformer", "mlp": "MLP"}
FAIR = [(f"{m}_{t}", "fair comparison") for t in TAGS for m in MODES]
FAIR += [(f"tfidf_fit_{t}", "fair comparison") for t in ("short", "long", "norm")] + [("lightgbm_fit", "fair comparison")]
LABEL = {"random": "Random step", "first_step": "First step", "last_step": "Last step",
         "first_error": "First tool error", "position_prior": "Positional prior",
         "logreg": "Logistic regression", "gbdt_pointwise": "GBDT (pointwise)",
         "lightgbm_rank": "LightGBM LambdaRank", "tfidf_step": "TF-IDF step text (LR)",
         "mlp_nocontext": "Per-step MLP (no context)", "transformer": "Hierarchical transformer"}
LABEL.update({f"{m}_{t}": f"{MODES[m]}, {TAGS[t]}" for m in MODES for t in TAGS})
LABEL.update({f"tfidf_fit_{t}": f"TF-IDF, {TAGS[t]}" for t in ("short", "long", "norm")})
LABEL["lightgbm_fit"] = "LightGBM (fair comparison)"


def load_split(split):
    out = {}
    for f in sorted(PRED.glob(f"*__{split}.pkl")):
        name = f.name.split("__")[0]
        m = re.match(r"(.+)_s(\d+)$", name)
        base, seed = (m.group(1), int(m.group(2))) if m else (name, None)
        out.setdefault(base, {})[seed] = pd.read_pickle(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    runs = pd.read_pickle(NAT_RUNS if a.split == "natural" else RUNS)
    R = runs[runs.split == a.split]
    preds = load_split(a.split)
    if not preds:
        raise SystemExit(f"no predictions for split {a.split}")

    per_run, rows = {}, []
    for base, fam in LADDER + FAIR:
        if base not in preds:
            continue
        seeds = preds[base]
        ms = {s: eval_preds(p, R) for s, p in seeds.items()}
        mean = sum(ms.values()) / len(ms)
        per_run[base] = (mean, ms)
        lo, hi = grouped_bootstrap(mean.top1, R.loc[mean.index, "group"])
        sd = np.std([m.top1.mean() for m in ms.values()], ddof=1) if len(ms) > 1 else np.nan
        rows.append(dict(model=LABEL[base], family=fam, n=len(mean), top1=mean.top1.mean(), ci_lo=lo, ci_hi=hi,
                         seed_sd=sd, top3=mean.top3.mean(), within1=mean.within1.mean(), mrr=mean.rr.mean(),
                         seeds=len(ms) if seeds.keys() != {None} else 0))
    allres = pd.DataFrame(rows)
    fair = allres[allres.family == "fair comparison"].reset_index(drop=True)
    res = allres[allres.family != "fair comparison"].reset_index(drop=True)
    res.to_csv(OUT / f"results_{a.split}.csv", index=False)

    # ---- significance tests (paired, same runs)
    def correct(base, seed):
        _, ms = per_run[base]
        m = ms[None] if None in ms else ms[seed]
        return (m.top1 >= 0.999).astype(int)

    pairs = [("transformer", "mlp_nocontext"), ("transformer", "lightgbm_rank"), ("transformer", "gbdt_pointwise"),
             ("lightgbm_rank", "logreg"), ("gbdt_pointwise", "logreg"), ("logreg", "tfidf_step"),
             ("transformer", "tfidf_step"), ("mlp_nocontext", "tfidf_step")]
    fair_pairs = [(f"full_{t}", y) for t in TAGS for y in (f"masked_{t}", f"mlp_{t}")]
    fair_pairs += [(f"{m}_{t}", f"tfidf_fit_{t}") for t in ("short", "long", "norm") for m in ("full", "mlp")]
    fair_pairs += [(f"full_{t}", "lightgbm_fit") for t in TAGS]

    def compare(pairs):
        out = []
        for x, y in pairs:
            if x not in per_run or y not in per_run:
                continue
            # paired grouped bootstrap of the seed-averaged accuracy difference
            d = (per_run[x][0].top1 - per_run[y][0].top1).dropna()
            lo, hi = grouped_bootstrap(d, R.loc[d.index, "group"])
            row = dict(comparison=f"{LABEL[x]} vs {LABEL[y]}", diff_top1=d.mean(), diff_ci_lo=lo, diff_ci_hi=hi)
            # McNemar once per seed (a model without seeds is compared with each seed of the other)
            sx, sy = set(per_run[x][1]), set(per_run[y][1])
            for seed in sorted((sx | sy) - {None}) or [None]:
                if (None not in sx and seed not in sx) or (None not in sy and seed not in sy):
                    continue
                cx, cy = correct(x, seed).align(correct(y, seed), join="inner")
                b, c = int(((cx == 1) & (cy == 0)).sum()), int(((cx == 0) & (cy == 1)).sum())
                tag = "" if seed is None else f"_s{seed}"
                row["only_first/second_right" + tag] = f"{b}/{c}"
                row["mcnemar_p" + tag] = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
            out.append(row)
        return out

    def test_table(rows):
        t = pd.DataFrame(rows)
        for c in t.columns:
            if c.startswith("mcnemar"):
                t[c] = t[c].map(lambda v: "" if pd.isna(v) else ("<0.0001" if v < 1e-4 else f"{v:.4f}"))
        return t.fillna("").round(4).to_markdown(index=False) if len(t) else "(none)"

    tests = compare(pairs)
    fair_tests = compare(fair_pairs)

    # ---- breakdowns for the main models
    main_models = [m for m in ["position_prior", "logreg", "lightgbm_rank", "gbdt_pointwise", "tfidf_step", "mlp_nocontext", "transformer"]
                   if m in per_run]
    fw = pd.DataFrame({LABEL[m]: per_run[m][0].top1.groupby(R.framework).mean() for m in main_models})
    fw.insert(0, "Random step", per_run["random"][0].top1.groupby(R.framework).mean())
    fw.insert(0, "runs", R.framework.value_counts())
    lenbin = pd.cut(R["T"], [0, 5, 10, 20, 40, 10_000], labels=["1-5", "6-10", "11-20", "21-40", "41+"])
    lb = pd.DataFrame({LABEL[m]: per_run[m][0].top1.groupby(lenbin, observed=False).mean() for m in main_models})
    lb.insert(0, "runs", lenbin.value_counts())
    # how often a wrong prediction lands right after the label (symptom instead of cause)
    sym = {}
    for m in main_models:
        seeds = preds[m]; p = seeds.get(0, seeds.get(None))
        off = []
        for r in R.index:
            if r in p:
                top, gold = int(np.argmax(p[r])), gold_steps(R.loc[r])
                off.append(0 if top in gold else top - int(R.loc[r, "label_idx"]))
        off = np.array(off)
        wrong = off[off != 0]
        sym[LABEL[m]] = {"wrong": len(wrong), "one_after_label": float(np.mean(wrong == 1)) if len(wrong) else np.nan,
                         "any_after_label": float(np.mean(wrong > 0)) if len(wrong) else np.nan}
    sym = pd.DataFrame(sym).T

    # ---- figures
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(res) + 1.2))
    colors = {"heuristic": "#BAB0AC", "per-step features": "#4C78A8", "per-step text": "#72B7B2",
              "per-step embeddings": "#F58518", "whole-run context": "#E45756"}
    y = np.arange(len(res))[::-1]
    ax.barh(y, res.top1, color=[colors[f] for f in res.family])
    ax.errorbar(res.top1, y, xerr=[res.top1 - res.ci_lo, res.ci_hi - res.top1], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_yticks(y, res.model)
    for yi, v, h in zip(y, res.top1, res.ci_hi):
        ax.text(max(v, h) + 0.01, yi, f"{v:.1%}", va="center", fontsize=8)
    ax.set_xlabel(f"Top-1 decisive-step accuracy ({a.split}, n={len(R)} runs, 95% grouped bootstrap CI)")
    ax.set_xlim(0, min(1.12, res.ci_hi.max() + 0.12))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for f, c in colors.items() if f in set(res.family)]
    ax.legend(handles, [f for f in colors if f in set(res.family)], fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / f"fig2_accuracy_{a.split}.png", dpi=160)

    if len(main_models):
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        for m in main_models:
            ax.plot(lb.index.astype(str), lb[LABEL[m]], marker="o", label=LABEL[m])
        ax.set(xlabel="steps in run", ylabel="top-1 accuracy", title=f"Accuracy by run length ({a.split})")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False); fig.tight_layout(); fig.savefig(FIG / f"fig3_by_length_{a.split}.png", dpi=160)

    nl = OUT / "neural_log.json"
    if nl.exists():
        log = json.loads(nl.read_text())
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for r in log["runs"]:
            h = pd.DataFrame(r["history"])
            ax.plot(h.epoch, h.val_top1, color="#E45756" if r["model"] == "transformer" else "#F58518",
                    alpha=0.8, label=f'{LABEL[r["model"]]} (seed {r["seed"]})' if r["seed"] == 0 else None)
        ax.set(xlabel="epoch", ylabel="validation top-1", title="Training curves (3 seeds each)")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIG / "fig4_training_curves.png", dpi=160)

    # ---- markdown report
    def pretty(res):
        fmt = res.copy()
        fmt["top-1 [95% CI]"] = [f"{t:.1%} [{l:.1%}, {h:.1%}]" for t, l, h in zip(res.top1, res.ci_lo, res.ci_hi)]
        for c in ["top3", "within1", "mrr"]:
            fmt[c] = fmt[c].map(lambda v: f"{v:.3f}")
        fmt["seed sd"] = res.seed_sd.map(lambda v: "" if np.isnan(v) else f"{v:.3f}")
        return fmt[["model", "family", "top-1 [95% CI]", "seed sd", "top3", "within1", "mrr"]].to_markdown(index=False)

    parts = [f"# Results on the `{a.split}` split ({len(R)} runs, {R.group.nunique()} task groups)\n",
             pretty(res),
             "\n## Paired comparisons (same runs)\n", test_table(tests),
             "\n## Top-1 by framework\n", fw.round(3).to_markdown(),
             "\n## Top-1 by run length\n", lb.round(3).to_markdown(),
             "\n## Where wrong predictions land (symptom-instead-of-cause check)\n", sym.round(3).to_markdown()]
    bl = OUT / "baselines_log.json"
    if bl.exists():
        pr = json.loads(bl.read_text()).get("artifact_probe", {})
        if a.split in pr:
            parts += ["\n## Injection-artifact probe (text of one step only)\n",
                      "```\n" + json.dumps(pr[a.split], indent=1) + "\n```",
                      "Terms most indicative of an injected step: " + ", ".join(pr.get("top_terms_for_injected", [])[:20])]
    if len(fair):
        fair.to_csv(OUT / f"results_fair_{a.split}.csv", index=False)
        parts += ["\n## Fair comparison (fit on 85% of train; not comparable with the main table)\n", pretty(fair),
                  "\n### Paired comparisons\n", test_table(fair_tests)]
    (OUT / f"results_{a.split}.md").write_text("\n".join(parts))

    # results log (one row per model per report run)
    logf = OUT / "results_log.csv"
    stamp = dt.datetime.now().isoformat(timespec="minutes")
    allres.assign(date=stamp, split=a.split).to_csv(logf, mode="a", header=not logf.exists(), index=False)
    print("\n".join(parts[:4]))
    print(f"\nWrote {OUT / f'results_{a.split}.md'} and figures in {FIG}")


if __name__ == "__main__":
    main()
