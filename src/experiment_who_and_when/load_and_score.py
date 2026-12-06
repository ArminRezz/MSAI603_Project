"""Who&When Raw parquet → Native rows, then scores. Called from experiment_who_and_when/run.py. Does not fit.

    data_in            Raw parquet → Native runs.pkl and steps.pkl
    sentence_vectors   sentence_vectors.npz, same frozen encoder as Pro
    score_fitted       rules, logistic regression, LightGBM, TF-IDF
    score_neural       per-step MLP and hierarchical transformer

Raw: Kevin355/Who_and_When, Hand-Crafted.parquet and Algorithm-Generated.parquet.
Each file has history, question, mistake_agent, mistake_step.
Hand-Crafted entry 0 is the human prompt and is dropped. Algorithm-Generated entry 0 is already a step.
"""

import re

import numpy as np
import pandas as pd

from helpers.s03_models_encode import embed_text, pick_device
from helpers.s03_models_tables import load_runs_steps, save_preds
from shared_paths import SAVED_MODELS, WHO_SENTENCE_VECTORS, WHO_RUNS, WHO_STEPS, PRO_RUNS

REPO = "Kevin355/Who_and_When"
REV = "59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c"
SUBSETS = {"Hand-Crafted": "ww_handcrafted", "Algorithm-Generated": "ww_algorithm"}
PRO_SPLITS = ("train", "validation", "test", "heldout_framework")


def agent_of(message):
    if message.get("name"):
        return str(message["name"])
    if message.get("role"):
        return str(message["role"])
    return "none"


def agent_base_name(agent):
    """'Orchestrator (-> WebSurfer)' becomes 'orchestrator'."""
    name = re.sub(r"\s*\(.*", "", str(agent))
    return name.strip().lower()


def matches_around_labeled_step(history, labeled_step, labeled_agent):
    """Is the named agent on the labeled step, and on the steps just before and after?"""
    agent_matches = {}
    for offset in (-2, -1, 0, 1, 2):
        index = labeled_step + offset
        if index < 0 or index >= len(history):
            agent_matches[offset] = False
            continue
        step_agent = agent_base_name(agent_of(history[index]))
        agent_matches[offset] = step_agent == labeled_agent
    return agent_matches


def opening_prompt_to_skip(history):
    """Hand-crafted logs open with the human question. That message is not a step."""
    if agent_of(history[0]).lower() == "human":
        return 1
    return 0


def history_as_steps(history, subset_name, skip_opening_prompt):
    from helpers.s01_data_in_build_steps import step_rows_for
    units = []
    for index, message in enumerate(history):
        if subset_name == "Hand-Crafted":
            agent = agent_base_name(agent_of(message))
        else:
            agent = agent_of(message)
        step = {"kind": "agent", "agent": agent, "output": message.get("content") or ""}
        units.append(((index,), step))
    units = units[skip_opening_prompt:]
    return units, step_rows_for


def read_one_record(subset_name, framework, row_number, record):
    history = [dict(message) for message in record.history]
    labeled_step = int(record.mistake_step)
    labeled_agent = agent_base_name(record.mistake_agent)
    agent_matches = matches_around_labeled_step(history, labeled_step, labeled_agent)
    in_range = 0 <= labeled_step < len(history)
    alignment_row = {"subset": framework, "in_range": in_range}
    for offset, hit in agent_matches.items():
        alignment_row[f"match{offset:+d}"] = hit
    if not in_range:
        return alignment_row, None, []

    skip_opening_prompt = opening_prompt_to_skip(history)
    assert labeled_step >= skip_opening_prompt
    units, step_rows_for = history_as_steps(history, subset_name, skip_opening_prompt)
    run_id = f"{framework}_{row_number:03d}"
    label_idx = labeled_step - skip_opening_prompt
    steps = step_rows_for(run_id, record.question, units, label_idx)
    run = {
        "run_id": run_id,
        "framework": framework,
        "benchmark": "who_and_when",
        "query": record.question,
        "T": len(units),
        "label_idx": label_idx,
        "gold_idx": [label_idx],
        "gt_step": str(labeled_step),
        "gt_agent": record.mistake_agent,
        "mode": None,
        "agent_match": agent_matches[0],
        "split": "who_and_when",
    }
    return alignment_row, run, steps


def mark_questions_also_in_pro(runs):
    """Same task groups as Pro, so a near-copy question is marked if it was in train or validation."""
    from helpers.s01_data_in_build_steps import group_tasks
    pro_runs = pd.read_pickle(PRO_RUNS)
    all_questions = runs["query"].tolist() + pro_runs["query"].tolist()
    groups = group_tasks(all_questions)
    runs["group"] = runs["query"].map(groups)
    seen_groups = {}
    for split_name in PRO_SPLITS:
        questions = pro_runs.loc[pro_runs["split"] == split_name, "query"]
        seen_groups[split_name] = set(questions.map(groups))
    train_or_validation = seen_groups["train"] | seen_groups["validation"]
    runs["task_in_train_or_validation"] = runs["group"].isin(train_or_validation)
    return seen_groups


def check_step_numbering(alignment):
    print("Step numbering check: share of runs whose labelled agent acts at mistake_step + offset")
    print(alignment.drop(columns="in_range").groupby("subset").mean().round(3).to_string())
    outside = ~alignment["in_range"]
    print("labels outside the history (run dropped):", outside.groupby(alignment["subset"]).sum().to_dict())
    match_rate = alignment.filter(like="match").mean()
    best_offset = match_rate.idxmax()
    assert best_offset == "match+0" and match_rate["match+0"] > 0.9, (
        "step numbering is not 0-based over the whole history"
    )


def data_in():
    # Raw parquet files → Native runs.pkl and steps.pkl. No Pro model is loaded.
    from huggingface_hub import hf_hub_download

    run_rows = []
    step_rows = []
    alignment_rows = []
    for subset_name, framework in SUBSETS.items():
        parquet_path = hf_hub_download(
            REPO, f"{subset_name}.parquet", repo_type="dataset", revision=REV,
        )
        records = pd.read_parquet(parquet_path)
        for row_number, record in enumerate(records.itertuples()):
            alignment_row, run, steps = read_one_record(subset_name, framework, row_number, record)
            alignment_rows.append(alignment_row)
            if run is None:
                continue
            run_rows.append(run)
            step_rows += steps

    alignment = pd.DataFrame(alignment_rows)
    check_step_numbering(alignment)

    runs = pd.DataFrame(run_rows).set_index("run_id")
    steps = pd.DataFrame(step_rows)
    seen_groups = mark_questions_also_in_pro(runs)
    steps = steps.merge(runs[["split", "framework", "group"]], left_on="run_id", right_index=True)
    assert (steps.groupby("run_id")["label"].sum() == 1).all()

    pro_steps = load_runs_steps()[1]
    column_difference = set(pro_steps.columns) ^ set(steps.columns)
    assert set(pro_steps.columns) == set(steps.columns), column_difference

    runs.to_pickle(WHO_RUNS)
    steps.to_pickle(WHO_STEPS)
    print(f"Saved {len(runs)} runs / {len(steps):,} steps: {runs.framework.value_counts().to_dict()}")
    print("runs kept although the labelled agent differs at the labelled step:", int((~runs.agent_match).sum()))
    overlap_counts = {
        split_name: int(runs["group"].isin(groups_in_split).sum())
        for split_name, groups_in_split in seen_groups.items()
    }
    print("shares a task with:", overlap_counts)
    length_summary = runs.groupby("framework")["T"].describe()[["min", "50%", "max"]]
    print("steps per run:", length_summary.to_dict("index"))


def load():
    runs = pd.read_pickle(WHO_RUNS)
    steps = pd.read_pickle(WHO_STEPS)
    assert (runs["split"] == "who_and_when").all()
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    return runs, steps


def sentence_vectors():
    # Same frozen encoder as the Pro run. Writes sentence_vectors.npz for this dataset only.
    from sentence_transformers import SentenceTransformer

    runs, steps = load()
    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", device=str(pick_device()),
    )
    step_strings = embed_text(steps)
    step_vectors = encoder.encode(
        step_strings, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
    ).astype(np.float16)

    questions = runs["query"].str.slice(0, 3000).tolist()
    question_vectors = encoder.encode(
        questions, batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
    ).astype(np.float16)

    np.savez(
        WHO_SENTENCE_VECTORS,
        step_emb=step_vectors,
        step_run=steps["run_id"].to_numpy().astype(str),
        step_idx=steps["idx"].to_numpy(),
        task_emb=question_vectors,
        task_run=runs.index.to_numpy().astype(str),
    )
    print("embedded", step_vectors.shape, question_vectors.shape)


def score_rules(steps, fitted):
    from s03_models.s01_rules import heuristic_scores
    for name, scores in heuristic_scores(steps, fitted["position_density"]).items():
        save_preds(name, "who_and_when", scores)


def score_one_saved_model(steps, name, scores):
    from helpers.s03_models_tables import run_scores
    assert np.isfinite(scores).all()
    steps_with_score = steps.copy()
    steps_with_score["s"] = scores
    save_preds(name, "who_and_when", run_scores(steps_with_score, "s"))


def score_fitted():
    # Rules, logistic regression, LightGBM, and TF-IDF, using the weights saved at fit time.
    import pickle
    from s02_feature_creation.s02_step_facts import build_features

    runs, steps = load()
    with open(SAVED_MODELS / "feature_models.pkl", "rb") as handle:
        fitted = pickle.load(handle)

    score_rules(steps, fitted)

    # Same 52 columns as training. The agent and kind lists are the ones saved at fit time.
    step_facts = build_features(steps, fitted["agent_vocab"], fitted["kind_vocab"])
    logreg_scores = fitted["logreg"].decision_function(fitted["scaler"].transform(step_facts))
    if fitted["tree_name"] == "lightgbm_rank":
        tree_scores = fitted["tree"].predict(step_facts)
    else:
        tree_scores = fitted["tree"].predict_proba(step_facts)[:, 1]
    word_scores = fitted["tfidf_lr"].decision_function(fitted["tfidf"].transform(steps["text"]))

    score_one_saved_model(steps, "logreg", logreg_scores)
    score_one_saved_model(steps, fitted["tree_name"], tree_scores)
    score_one_saved_model(steps, "tfidf_step", word_scores)
    print("saved feature-model predictions for", len(runs), "runs (not scored)")


def score_neural():
    # Per-step MLP and hierarchical transformer, one checkpoint per seed. Nothing is fit.
    import helpers.s03_models_neural as neural

    runs, steps = load()
    saved = np.load(WHO_SENTENCE_VECTORS)
    same_run = steps["run_id"].to_numpy().astype(str) == saved["step_run"]
    same_index = steps["idx"].to_numpy() == saved["step_idx"]
    assert same_run.all() and same_index.all()

    step_vectors = saved["step_emb"].astype(np.float32)
    question_vectors = {}
    for run_id, vector in zip(saved["task_run"], saved["task_emb"].astype(np.float32)):
        question_vectors[run_id] = vector

    device = pick_device()
    checkpoints = sorted(SAVED_MODELS.glob("*_s[0-9].pt"))
    for path in checkpoints:
        network, checkpoint = neural.load_model(path, device)
        # A position past the longest training run has no trained embedding. Use the last trained one.
        items_by_run = neural.make_items(
            runs, steps, step_vectors, question_vectors,
            checkpoint["agents"], checkpoint["kinds"],
            max_pos=checkpoint["max_train_pos"],
        )
        items = list(items_by_run.values())
        scores = neural.predict(network, items, device)
        assert len(scores) == len(runs)
        for vector in scores.values():
            assert np.isfinite(vector).all()
        name = f"{checkpoint['name']}_s{checkpoint['seed']}"
        save_preds(name, "who_and_when", scores)
        print("saved", path.stem, "max trained position", checkpoint["max_train_pos"])
