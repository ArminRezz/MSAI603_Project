"""Raw run → Native rows. Called from s01_data_in/s03_build_steps.py.

units_for and gt_coord are the step-number rule for each agent system.
is_injected is not copied onto the Native step row.
"""

import json
import re
from collections import Counter, defaultdict

import pandas as pd

from helpers.s01_data_in_native_run import norm_hash, split_of
from helpers.s01_data_in_native_step import err_field, err_text, loadj, step_agent, step_text, words
from shared_paths import DATA_IN_DIR, PRO_RAW_RUNS, PRO_RUNS, PRO_STEPS


def entries_of(traj):
    # The log is usually a list. Some frameworks wrap that list in a dict.
    traj = loadj(traj)
    if isinstance(traj, dict):  # some logs wrap the list
        for k in ("steps", "messages", "history", "trajectory"):
            if isinstance(traj.get(k), list):
                traj = traj[k]
                break
    if not isinstance(traj, list):
        return []
    return [e if isinstance(e, dict) else {"content": e} for e in traj]


# the question, and a copied final answer, are not steps an agent took
PROMPT_KINDS = {"user", "system", "task", "human", "final_answer"}


def drop_prompt_entries(entries):
    """Leave out the opening question and a copied final answer."""
    return [e for e in entries if str(e.get("kind", "")).lower() not in PROMPT_KINDS]


def alfagent_units(body):
    # step_number in the log, 1-based.
    units = []
    for entry in body:
        units.append(((int(entry["step_number"]),), entry))
    return units


def smolagents_units(body):
    # A leading planning entry is step 0. Otherwise the first body entry is step 1.
    if body and body[0].get("kind") == "planning":
        first_number = 0
    else:
        first_number = 1
    units = []
    for index, entry in enumerate(body):
        units.append(((index + first_number,), entry))
    return units


def magentic_units(body):
    # (round, position). The raw label writes this as "7.1".
    units = []
    for entry in body:
        units.append(((int(entry["round"]), int(entry["position"])), entry))
    return units


def mathchat_units(body):
    units = []
    for entry in body:
        coord = (int(entry["round"]), int(entry["position"]), entry["agent_id"])
        units.append((coord, entry))
    return units


def metagpt_units(body):
    units = []
    for entry in body:
        units.append(((int(entry["stage"]), entry["agent_id"]), entry))
    return units


def macnet_units(body):
    # (which agent, in the order they first appear; which step of that agent; agent id)
    order = []
    seen = Counter()
    units = []
    for entry in body:
        agent = entry["agent_id"]
        if agent not in order:
            order.append(agent)
        units.append(((order.index(agent), seen[agent], agent), entry))
        seen[agent] += 1
    return units


def debate_units(body):
    # One unit per turn: (round, agent).
    units = []
    for entry in body:
        round_number = int(entry["round"])
        for turn in loadj(entry["turns"]):
            step = dict(turn, kind="turn")
            units.append(((round_number, turn["agent_id"]), step))
    return units


def units_for(framework, entries):
    """Candidate steps of one run: list of (coord, entry), in order of execution.

    coord is that agent system's own step number. gt_coord() returns the same shape.
    """
    body = drop_prompt_entries(entries)
    if framework == "alfagent":
        return alfagent_units(body)
    if framework == "smolagents":
        return smolagents_units(body)
    if framework == "magentic-one":
        return magentic_units(body)
    if framework == "mathchat":
        return mathchat_units(body)
    if framework == "metagpt":
        return metagpt_units(body)
    if framework == "macnet":
        return macnet_units(body)
    if framework in ("debate", "dylan"):
        return debate_units(body)
    raise ValueError(f"no step rule for framework {framework}")


def debate_label(gt):
    # Several named agents means there is no single step to mark.
    agents = gt["agents"]
    if len(agents) != 1:
        return None, "several agents jointly at fault"
    coord = (int(gt["round"]), agents[0])
    return coord, [coord]


def macnet_label(gt):
    # accepted_predictions can list more than one equally correct step.
    primary = (int(gt["round"]), int(gt["position"]), gt["agent"])
    accepted = [primary]
    for prediction in gt.get("accepted_predictions") or []:
        round_number, position = str(prediction["step_coord"]).split(".")
        accepted.append((int(round_number), int(position), prediction["agent_name"]))
    return primary, sorted(set(accepted))


def gt_coord(framework, gt):
    """The labeled step, in the same coordinate shape units_for() uses.

    Returns (None, reason) when there is no single decisive step.
    The second value is a list of equally correct coordinates when there is one.
    """
    if framework in ("debate", "dylan"):
        return debate_label(gt)
    if framework == "magentic-one":
        primary = tuple(int(part) for part in str(gt["step"]).split("."))
    elif framework == "mathchat":
        primary = (int(gt["round"]), int(gt["position"]), gt["agent"])
    elif framework == "metagpt":
        primary = (int(gt["stage"]), gt["agent"])
    elif framework == "macnet":
        return macnet_label(gt)
    else:
        primary = (int(gt["step"]),)
    return primary, [primary]


def agent_match(a, b):
    if not a or not b:
        return None
    a, b = a.lower(), b.lower()
    return a == b or a in b or b in a


def question_word_lists(queries):
    word_lists = {}
    for question in set(queries):
        word_lists[question] = re.findall(r"[a-z0-9]+", question.lower())
    return word_lists


def phrases_in_each_question(word_lists, phrase_length):
    """Every run of k words. A short question is one phrase: the whole question."""
    phrases = {}
    for question, word_list in word_lists.items():
        phrase_count = max(1, len(word_list) - phrase_length + 1)
        phrases[question] = {
            " ".join(word_list[start:start + phrase_length]) for start in range(phrase_count)
        }
    return phrases


def distinctive_phrases(phrases, max_questions_per_phrase):
    """Phrases rare enough to identify a task, and which questions contain them."""
    phrase_count = Counter(
        phrase for question_phrases in phrases.values() for phrase in question_phrases
    )
    distinctive = {}
    questions_with_phrase = defaultdict(list)
    for question in sorted(phrases):
        kept = {phrase for phrase in phrases[question] if phrase_count[phrase] <= max_questions_per_phrase}
        distinctive[question] = kept
        for phrase in kept:
            questions_with_phrase[phrase].append(question)
    return distinctive, questions_with_phrase


def shared_phrase_counts(questions_with_phrase):
    """How many distinctive phrases each pair of questions shares."""
    shared = Counter()
    for questions in questions_with_phrase.values():
        for left_index in range(len(questions)):
            for right_index in range(left_index + 1, len(questions)):
                pair = (questions[left_index], questions[right_index])
                shared[pair] += 1
    return shared


def group_tasks(queries, k=8, max_df=8, min_share=0.5):
    """One group id per question, so near-copy tasks stay in the same split.

    Exact copies share a group. So do questions that share most of their
    distinctive k-word phrases. A phrase used by more than max_df questions
    is boilerplate and does not count.
    """
    word_lists = question_word_lists(queries)
    phrases = phrases_in_each_question(word_lists, k)
    distinctive, questions_with_phrase = distinctive_phrases(phrases, max_df)
    shared = shared_phrase_counts(questions_with_phrase)

    parent = {question: question for question in phrases}

    def find(question):
        """The group this question currently belongs to."""
        while parent[question] != question:
            parent[question] = parent[parent[question]]
            question = parent[question]
        return question

    # Exact copies of the same words share a group.
    first_with_these_words = {}
    for question in sorted(word_lists):
        key = " ".join(word_lists[question])
        if key not in first_with_these_words:
            first_with_these_words[key] = question
        parent[find(question)] = find(first_with_these_words[key])

    # Near-copies: enough shared phrases, relative to the shorter question.
    for (left, right), n_shared in shared.items():
        shorter = min(len(distinctive[left]), len(distinctive[right]))
        if n_shared / shorter >= min_share:
            root_left, root_right = sorted((find(left), find(right)))
            parent[root_right] = root_left

    return {question: norm_hash(find(question)) for question in phrases}


def one_step_row(run_id, index, step_count, coord, entry, query_words, previous_agent, label_idx):
    """One Native step row. label is 1 only on the decisive step."""
    text = step_text(entry)
    agent = step_agent(entry) or "none"
    kind = str(entry.get("kind") or entry.get("role") or "none")
    step_words = words(text)
    overlap = len(query_words & step_words) / max(1, len(query_words | step_words))
    if previous_agent is not None and agent != previous_agent:
        handoff = 1
    else:
        handoff = 0
    if step_count > 1:
        rel_pos = index / (step_count - 1)
    else:
        rel_pos = 0.0
    row = {
        "run_id": run_id,
        "idx": index,
        "step_id": ".".join(map(str, coord)),
        "T": step_count,
        "agent": agent,
        "kind": kind,
        "text": text,
        "etext": step_text(entry, max_field=350),
        "err_field": err_field(entry),
        "err_text": err_text(entry),
        "is_final": int(bool(entry.get("is_final_answer"))),
        "has_code": int(bool(entry.get("code"))),
        "n_chars": len(text),
        "overlap": overlap,
        "handoff": handoff,
        "rel_pos": rel_pos,
        "label": int(index == label_idx),
    }
    return row, agent


def step_rows_for(run_id, query, units, label_idx):
    """One dict per step. The experiment uses this too, so those rows have the same columns."""
    step_count = len(units)
    query_words = words(query)
    previous_agent = None
    rows = []
    for index, (coord, entry) in enumerate(units):
        row, previous_agent = one_step_row(
            run_id, index, step_count, coord, entry, query_words, previous_agent, label_idx,
        )
        rows.append(row)
    return rows


def choose_split(framework, group, fully_held_out, half_held_out):
    """Training / validation / test by task, so near-copy runs do not leak across splits.

    half_held_out: half the tasks go to train, half to heldout_framework.
    fully_held_out: never used to fit.
    """
    if framework in fully_held_out:
        return "heldout_framework"
    if framework in half_held_out:
        coin = split_of("half" + group, train=0.5, validation=0.5)
        if coin == "train":
            return "heldout_framework"
        return "train"
    return split_of(group)


def load_downloaded_runs():
    """data/whowhen_pro/downloaded_runs.pkl. One row per run, from s02_download_whowhen_pro.py."""
    return pd.read_pickle(PRO_RAW_RUNS)


def unpack_runs(raw, drop_frameworks):
    """Read task, trajectory, and ground_truth. Skip frameworks we chose to leave out."""
    parsed, dropped = [], Counter()
    for r in raw.itertuples():
        if r.framework in drop_frameworks:
            dropped[f"{r.framework}: framework dropped"] += 1
            continue
        task = loadj(r.task) or {}
        gt = loadj(r.ground_truth) or {}
        if not isinstance(task, dict):
            task = {"query": str(task)}
        parsed.append(dict(run_id=r.id, framework=r.framework, benchmark=r.benchmark,
                           query=str(task.get("query") or ""), entries=entries_of(r.trajectory), gt=gt))
    return parsed, dropped


def named_agent(ground_truth):
    if ground_truth.get("agent"):
        return ground_truth.get("agent")
    agents = ground_truth.get("agents") or [None]
    return agents[0]


def native_run_row(item, units, label_idx, gold, primary, named, groups):
    return {
        "run_id": item["run_id"],
        "framework": item["framework"],
        "benchmark": item["benchmark"],
        "query": item["query"],
        "T": len(units),
        "label_idx": label_idx,
        "gold_idx": gold,
        "gt_step": ".".join(map(str, primary)),
        "gt_agent": named,
        "mode": item["gt"].get("mode"),
        "group": groups[item["query"]],
    }


def label_each_run(parsed, groups, already_dropped):
    """One Native run row and its step rows. Drop a run with no single decisive step."""
    run_rows = []
    step_rows = []
    dropped = Counter(already_dropped)
    align = []
    for item in parsed:
        framework = item["framework"]
        units = units_for(framework, item["entries"])
        coordinates = [coord for coord, _entry in units]
        primary, accepted = gt_coord(framework, item["gt"])
        # Several agents at fault: there is no single step to label.
        if primary is None:
            dropped[f"{framework}: {accepted}"] += 1
            align.append((framework, "joint", None))
            continue
        assert len(set(coordinates)) == len(coordinates), f"duplicate step coordinates in {item['run_id']}"
        if any(coord not in coordinates for coord in accepted):
            dropped[f"{framework}: label not found"] += 1
            align.append((framework, "missing", None))
            continue
        label_idx = coordinates.index(primary)
        gold = sorted(coordinates.index(coord) for coord in accepted)
        named = named_agent(item["gt"])
        labeled_entry = units[label_idx][1]
        align.append((framework, "ok", agent_match(step_agent(labeled_entry), named)))
        step_rows += step_rows_for(item["run_id"], item["query"], units, label_idx)
        run_rows.append(native_run_row(item, units, label_idx, gold, primary, named, groups))
    return run_rows, step_rows, dropped, align


def heldout_names(runs, heldout_arg):
    # No list was passed: hold out the 3rd and 6th largest frameworks.
    if heldout_arg is None:
        order = list(runs.framework.value_counts().index)
        return [order[i] for i in (2, 5) if i < len(order)]
    return heldout_arg


def assign_splits(runs, steps, heldout_arg, half_heldout, dropped_frameworks):
    """train / validation / test by task. half_heldout is split 50/50 with train."""
    heldout = heldout_names(runs, heldout_arg)
    half = set(half_heldout)
    # Near-copy questions share a group, so choose_split sees the group, not the run.
    runs["split"] = [choose_split(fw, g, set(heldout), half)
                     for fw, g in zip(runs.framework, runs.group)]
    if half:
        heldout = sorted(set(heldout) | half)
        hh = runs[runs.framework.isin(half)]
        assert not set(hh[hh.split == "heldout_framework"].group) & set(runs[runs.split == "train"].group), \
            "a task of the held-out half also appears in train"
    (DATA_IN_DIR / "split_config.json").write_text(json.dumps({"dropped_frameworks": dropped_frameworks, "half_heldout": sorted(half),
                                                       "heldout_frameworks": heldout}, indent=1))
    steps = steps.merge(runs[["split", "framework", "group"]], left_on="run_id", right_index=True)
    train_groups = set(runs.loc[runs.split == "train", "group"])
    ho = runs[runs.split == "heldout_framework"]
    overlap = ho.group.isin(train_groups).mean() if len(ho) else 0.0
    leak = {s: runs.loc[runs.split == s, "group"].isin(train_groups).sum() for s in ("validation", "test")}
    assert leak["validation"] == 0 and leak["test"] == 0, "group leakage between splits"
    return runs, steps, heldout, half, overlap


def save_model_tables(runs, steps):
    """The two files the models read. One row per run, and one row per step."""
    runs.to_pickle(PRO_RUNS)
    steps.to_pickle(PRO_STEPS)

