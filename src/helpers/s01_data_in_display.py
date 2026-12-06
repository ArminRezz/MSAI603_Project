"""Step 1 display, after Native rows are saved. Does not change runs.pkl or steps.pkl.

Writes: outputs/01_data_in/ — label_alignment.csv, dataset_stats.md, example_run.md, run_lengths.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shared_paths import DATA_IN_DIR


def report_label_alignment(align):
    """How often the step number landed on the raw label, per framework."""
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
    best.to_csv(DATA_IN_DIR / "label_alignment.csv")
    return best


def write_dataset_stats(raw, runs, steps, dropped, alignment, heldout, half, overlap, dropped_frameworks):
    """outputs/01_data_in/dataset_stats.md. Counts and split sizes. Does not change the Native tables."""
    sib = runs.groupby("group").size()
    fw_counts = runs.framework.value_counts()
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
             f"- Frameworks dropped by choice: {dropped_frameworks or 'none'}",
             "- Split sizes (runs): " + ", ".join(f"{k} {v:,}" for k, v in runs.split.value_counts().items()),
             f"- Expected accuracy of a uniform random guess (test): "
             f"{(1 / runs.loc[runs.split == 'test', 'T']).mean():.3f}",
             "\n## Label alignment per framework\n",
             alignment.round(3).to_markdown(),
             "\n## Runs by framework and split\n",
             pd.crosstab(runs.framework, runs.split).to_markdown(),
             "\n## Error modes (top 20)\n",
             runs["mode"].value_counts().head(20).to_frame("runs").to_markdown()]
    (DATA_IN_DIR / "dataset_stats.md").write_text("\n".join(lines))
    print("\n".join(lines[:14]))


def write_length_figure(runs):
    """outputs/01_data_in/run_lengths.png. How long runs are, and where the answer step sits."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].hist(runs["T"].clip(upper=runs["T"].quantile(.99)), bins=40, color="#4C78A8")
    ax[0].set(title="Steps per failed run", xlabel="steps (T)", ylabel="runs")
    relpos = runs.label_idx / (runs["T"] - 1).clip(lower=1)
    ax[1].hist(relpos, bins=20, range=(0, 1), color="#F58518")
    ax[1].set(title="Where the decisive step falls", xlabel="relative position (0 = first, 1 = last)", ylabel="runs")
    fig.tight_layout()
    fig.savefig(DATA_IN_DIR / "run_lengths.png", dpi=160)


def write_example_run(runs, steps):
    """outputs/01_data_in/example_run.md. One short run, so a person can see a Native step row with label 1."""
    ex_id = runs[(runs["T"] >= 5) & (runs["T"] <= 9)].index[:1]
    if len(ex_id):
        ex = steps[steps.run_id == ex_id[0]].sort_values("idx")
        ex = ex.assign(text=ex.text.str.replace("\n", " ").str.slice(0, 90))
        (DATA_IN_DIR / "example_run.md").write_text(
            f"Run {ex_id[0]} ({runs.loc[ex_id[0], 'framework']}, {runs.loc[ex_id[0], 'benchmark']})\n\n"
            + ex[["idx", "step_id", "agent", "kind", "err_field", "err_text", "rel_pos", "label", "text"]]
            .round(2).to_markdown(index=False))
