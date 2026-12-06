"""Step 4. Saved scores → top-1 table, paired comparisons, and figures.

Called from src/write_top1_report.py.
"""
import datetime as dt
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from helpers.s04_display_bootstrap import grouped_bootstrap
from helpers.s03_models_scoring import eval_preds, gold_steps
from shared_paths import FIT_DIR, LOGS_DIR, report_dir, scores_dir

COLORS = {"heuristic": "#BAB0AC", "per-step features": "#4C78A8", "per-step text": "#72B7B2",
          "one step at a time": "#F58518", "whole run": "#E45756"}


def load_predictions(split):
    """outputs/03_fit/scores/<split>/<model>.pkl. Seeds of one model stay together."""
    out = {}
    folder = scores_dir(split)
    if not folder.exists():
        return out
    for f in sorted(folder.glob("*.pkl")):
        name = f.stem
        m = re.match(r"(.+)_s(\d+)$", name)
        base, seed = (m.group(1), int(m.group(2))) if m else (name, None)
        out.setdefault(base, {})[seed] = pd.read_pickle(f)
    return out


def average_seed_frames(by_seed):
    # Add the per-run tables, then divide, so each seed counts equally.
    frames = list(by_seed.values())
    averaged = frames[0]
    for frame in frames[1:]:
        averaged = averaged + frame
    return averaged / len(frames)


def one_model_row(model_name, family, by_seed, runs, label):
    """One table row: mean one-guess accuracy across seeds, and a grouped interval."""
    averaged = average_seed_frames(by_seed)
    low, high = grouped_bootstrap(averaged.top1, runs.loc[averaged.index, "group"])
    if len(by_seed) > 1:
        seed_means = [frame.top1.mean() for frame in by_seed.values()]
        seed_sd = float(np.std(seed_means, ddof=1))
    else:
        seed_sd = np.nan
    if set(by_seed.keys()) == {None}:
        n_seeds = 0
    else:
        n_seeds = len(by_seed)
    row = {
        "model": label[model_name],
        "family": family,
        "n": len(averaged),
        "top1": averaged.top1.mean(),
        "ci_lo": low,
        "ci_hi": high,
        "seed_sd": seed_sd,
        "top3": averaged.top3.mean(),
        "within1": averaged.within1.mean(),
        "mrr": averaged.rr.mean(),
        "seeds": n_seeds,
    }
    return averaged, row


def score_models(preds, runs, ladder, label):
    """Mean one-guess accuracy across seeds, with a grouped bootstrap interval."""
    per_run = {}
    rows = []
    # ladder is the table order from write_top1_report.py. A model with no score file is skipped.
    for model_name, family in ladder:
        if model_name not in preds:
            continue
        by_seed = {}
        for seed, predictions in preds[model_name].items():
            by_seed[seed] = eval_preds(predictions, runs)
        averaged, row = one_model_row(model_name, family, by_seed, runs, label)
        per_run[model_name] = (averaged, by_seed)
        rows.append(row)
    results = pd.DataFrame(rows).reset_index(drop=True)
    return results, per_run, results


def run_was_correct(per_run, model_name, seed):
    """1 when that seed's one guess was right. A model with no seed uses the only score file."""
    by_seed = per_run[model_name][1]
    if None in by_seed:
        frame = by_seed[None]
    else:
        frame = by_seed[seed]
    return (frame.top1 >= 0.999).astype(int)


def paired_comparisons(per_run, runs, label):
    """Same runs, two models. The interval is a grouped bootstrap of the accuracy difference.

    McNemar counts runs only one of the two models got right. A seed with no file is skipped.
    """
    pairs = [
        ("hierarchical_transformer", "per_step_mlp"),
        ("hierarchical_transformer", "lightgbm_rank"),
        ("hierarchical_transformer", "gbdt_pointwise"),
        ("lightgbm_rank", "logreg"),
        ("gbdt_pointwise", "logreg"),
        ("logreg", "tfidf_step"),
        ("hierarchical_transformer", "tfidf_step"),
        ("per_step_mlp", "tfidf_step"),
    ]
    rows = []
    for first_name, second_name in pairs:
        if first_name not in per_run or second_name not in per_run:
            continue
        difference = (per_run[first_name][0].top1 - per_run[second_name][0].top1).dropna()
        low, high = grouped_bootstrap(difference, runs.loc[difference.index, "group"])
        row = {
            "comparison": f"{label[first_name]} vs {label[second_name]}",
            "diff_top1": difference.mean(),
            "diff_ci_lo": low,
            "diff_ci_hi": high,
        }
        first_seeds = set(per_run[first_name][1])
        second_seeds = set(per_run[second_name][1])
        numbered = sorted(seed for seed in (first_seeds | second_seeds) if seed is not None)
        if numbered:
            seeds_to_compare = numbered
        else:
            seeds_to_compare = [None]
        for seed in seeds_to_compare:
            if None not in first_seeds and seed not in first_seeds:
                continue
            if None not in second_seeds and seed not in second_seeds:
                continue
            first_correct = run_was_correct(per_run, first_name, seed)
            second_correct = run_was_correct(per_run, second_name, seed)
            first_correct, second_correct = first_correct.align(second_correct, join="inner")
            only_first = int(((first_correct == 1) & (second_correct == 0)).sum())
            only_second = int(((first_correct == 0) & (second_correct == 1)).sum())
            if seed is None:
                tag = ""
            else:
                tag = f"_s{seed}"
            row["only_first/second_right" + tag] = f"{only_first}/{only_second}"
            disagreements = only_first + only_second
            if disagreements:
                p_value = binomtest(only_first, disagreements, 0.5).pvalue
            else:
                p_value = 1.0
            row["mcnemar_p" + tag] = p_value
        rows.append(row)
    return rows


REPORT_MODELS = [
    "position_prior", "logreg", "lightgbm_rank", "gbdt_pointwise", "tfidf_step",
    "per_step_mlp", "hierarchical_transformer",
]
LENGTH_BINS = [0, 5, 10, 20, 40, 10_000]
LENGTH_LABELS = ["1-5", "6-10", "11-20", "21-40", "41+"]


def models_in_this_report(per_run):
    return [name for name in REPORT_MODELS if name in per_run]


def top1_by_framework(per_run, runs, label):
    model_names = models_in_this_report(per_run)
    by_framework = pd.DataFrame({
        label[name]: per_run[name][0].top1.groupby(runs.framework).mean() for name in model_names
    })
    by_framework.insert(0, "Random step", per_run["random"][0].top1.groupby(runs.framework).mean())
    by_framework.insert(0, "runs", runs.framework.value_counts())
    return by_framework


def top1_by_length(per_run, runs, label):
    model_names = models_in_this_report(per_run)
    length_bin = pd.cut(runs["T"], LENGTH_BINS, labels=LENGTH_LABELS)
    by_length = pd.DataFrame({
        label[name]: per_run[name][0].top1.groupby(length_bin, observed=False).mean() for name in model_names
    })
    by_length.insert(0, "runs", length_bin.value_counts())
    return by_length


def guess_offsets(scores_by_run, runs):
    """How many steps the guess sits after the labeled step. 0 means the guess was right."""
    offsets = []
    for run_id in runs.index:
        if run_id not in scores_by_run:
            continue
        scores = scores_by_run[run_id]
        guess = int(np.argmax(scores))
        gold = gold_steps(runs.loc[run_id])
        if guess in gold:
            offsets.append(0)
        else:
            offsets.append(guess - int(runs.loc[run_id, "label_idx"]))
    return np.array(offsets)


def where_wrong_guesses_land(preds, per_run, runs, label):
    symptoms = {}
    for model_name in models_in_this_report(per_run):
        seeds = preds[model_name]
        if 0 in seeds:
            scores_by_run = seeds[0]
        else:
            scores_by_run = seeds[None]
        offsets = guess_offsets(scores_by_run, runs)
        wrong = offsets[offsets != 0]
        if len(wrong) == 0:
            one_after = np.nan
            any_after = np.nan
        else:
            one_after = float(np.mean(wrong == 1))
            any_after = float(np.mean(wrong > 0))
        symptoms[label[model_name]] = {
            "wrong": len(wrong),
            "one_after_label": one_after,
            "any_after_label": any_after,
        }
    return pd.DataFrame(symptoms).T


def breakdowns(preds, per_run, runs, label):
    """Top-1 by framework, by run length, and how far a wrong guess sits from the label."""
    by_framework = top1_by_framework(per_run, runs, label)
    by_length = top1_by_length(per_run, runs, label)
    symptoms = where_wrong_guesses_land(preds, per_run, runs, label)
    return by_framework, by_length, symptoms


def save_accuracy_figure(results, split, n_runs):
    # One bar per model. The whisker is the grouped 95% interval.
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(results) + 1.2))
    y = np.arange(len(results))[::-1]
    ax.barh(y, results.top1, color=[COLORS[family] for family in results.family])
    ax.errorbar(results.top1, y, xerr=[results.top1 - results.ci_lo, results.ci_hi - results.top1],
                fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_yticks(y, results.model)
    for yi, value, high in zip(y, results.top1, results.ci_hi):
        ax.text(max(value, high) + 0.01, yi, f"{value:.1%}", va="center", fontsize=8)
    ax.set_xlabel(f"Top-1 decisive-step accuracy ({split}, n={n_runs} runs, 95% grouped bootstrap CI)")
    ax.set_xlim(0, min(1.12, results.ci_hi.max() + 0.12))
    families_shown = [family for family in COLORS if family in set(results.family)]
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[family]) for family in families_shown]
    ax.legend(handles, families_shown, fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(report_dir(split) / "accuracy.png", dpi=160)


def save_length_figure(by_length, split):
    if len(by_length.columns) <= 1:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for column in by_length.columns:
        if column == "runs":
            continue
        ax.plot(by_length.index.astype(str), by_length[column], marker="o", label=column)
    ax.set(xlabel="steps in run", ylabel="top-1 accuracy", title=f"Accuracy by run length ({split})")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(report_dir(split) / "by_length.png", dpi=160)


def save_training_figure(per_run):
    log_path = FIT_DIR / "neural_training_log.json"
    if not log_path.exists() or not per_run:
        return
    log = json.loads(log_path.read_text())
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for record in log["runs"]:
        history = pd.DataFrame(record["history"])
        if "validation_top1" in history.columns:
            y_column = "validation_top1"
        else:
            y_column = "val_top1"
        whole_run = record["model"] in ("hierarchical_transformer", "transformer")
        if whole_run:
            shown = "Hierarchical transformer"
            color = "#E45756"
        else:
            shown = "Per-step MLP"
            color = "#F58518"
        if record["seed"] == 0:
            legend = f"{shown} (seed {record['seed']})"
        else:
            legend = None
        ax.plot(history.epoch, history[y_column], color=color, alpha=0.8, label=legend)
    ax.set(xlabel="epoch", ylabel="validation top-1", title="Training curves (3 seeds each)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIT_DIR / "training_curves.png", dpi=160)


def save_figures(results, by_length, per_run, split, n_runs):
    save_accuracy_figure(results, split, n_runs)
    save_length_figure(by_length, split)
    save_training_figure(per_run)


def _format_p_value(value):
    if pd.isna(value):
        return ""
    if value < 1e-4:
        return "<0.0001"
    return f"{value:.4f}"


def _format_three_decimals(value):
    return f"{value:.3f}"


def _format_seed_sd(value):
    if np.isnan(value):
        return ""
    return f"{value:.3f}"


def _tests_markdown(rows):
    table = pd.DataFrame(rows)
    if not len(table):
        return "(none)"
    for column in table.columns:
        if column.startswith("mcnemar"):
            table[column] = table[column].map(_format_p_value)
    return table.fillna("").round(4).to_markdown(index=False)


def _pretty(results):
    formatted = results.copy()
    intervals = []
    for top1, low, high in zip(results.top1, results.ci_lo, results.ci_hi):
        intervals.append(f"{top1:.1%} [{low:.1%}, {high:.1%}]")
    formatted["top-1 [95% CI]"] = intervals
    for column in ["top3", "within1", "mrr"]:
        formatted[column] = formatted[column].map(_format_three_decimals)
    formatted["seed sd"] = results.seed_sd.map(_format_seed_sd)
    columns = ["model", "family", "top-1 [95% CI]", "seed sd", "top3", "within1", "mrr"]
    return formatted[columns].to_markdown(index=False)


def write_report(res, tests, by_framework, by_length, symptoms, runs, split, allres):
    parts = [f"# Results on the `{split}` split ({len(runs)} runs, {runs.group.nunique()} task groups)\n",
             _pretty(res),
             "\n## Paired comparisons (same runs)\n", _tests_markdown(tests),
             "\n## Top-1 by framework\n", by_framework.round(3).to_markdown(),
             "\n## Top-1 by run length\n", by_length.round(3).to_markdown(),
             "\n## Where wrong predictions land (symptom-instead-of-cause check)\n", symptoms.round(3).to_markdown()]
    bl = FIT_DIR / "baseline_training_log.json"
    if bl.exists():
        pr = json.loads(bl.read_text()).get("artifact_probe", {})
        if split in pr:
            parts += ["\n## Injection-artifact probe (text of one step only)\n",
                      "```\n" + json.dumps(pr[split], indent=1) + "\n```",
                      "Terms most indicative of an injected step: " + ", ".join(pr.get("top_terms_for_injected", [])[:20])]
    folder = report_dir(split)
    (folder / "results.md").write_text("\n".join(parts))
    logf = LOGS_DIR / "results_log.csv"
    stamp = dt.datetime.now().isoformat(timespec="minutes")
    allres.assign(date=stamp, split=split).to_csv(logf, mode="a", header=not logf.exists(), index=False)
    print("\n".join(parts[:4]))
    print(f"\nWrote {folder / 'results.md'}")
