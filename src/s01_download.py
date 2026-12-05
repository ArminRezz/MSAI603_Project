"""Step 1: download the Who&When Pro *text* split and save it as data/raw_text.pkl.

    python src/s01_download.py              # real data from Hugging Face
    python src/s01_download.py --synthetic  # tiny fake dataset for a smoke test

Tries, in order: text-split files on the main branch, the auto-converted
Parquet branch, then datasets.load_dataset(split="text").
"""
import argparse
import json
import random
import re
import sys

import pandas as pd

from common import RAW, loadj

REPO = "Leoxx/whowhen_pro"
COLS = ["id", "framework", "benchmark", "task", "trajectory", "ground_truth", "extras"]


def _read_any(path):
    p = str(path)
    if p.endswith(".parquet"):
        return pd.read_parquet(p)
    if p.endswith(".jsonl"):
        return pd.read_json(p, lines=True)
    if p.endswith(".json"):
        try:
            return pd.read_json(p)
        except ValueError:
            return pd.read_json(p, lines=True)
    raise ValueError(p)


def download_real():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    is_text = re.compile(r"(^|[/_.-])text([/_.-]|$)", re.I)
    for rev in ("main", "refs/convert/parquet"):
        try:
            files = api.list_repo_files(REPO, repo_type="dataset", revision=rev)
        except Exception as e:  # noqa: BLE001
            print(f"[{rev}] could not list files: {e}")
            continue
        data_files = [f for f in files if f.endswith((".parquet", ".jsonl", ".json"))]
        print(f"[{rev}] {len(data_files)} data files, e.g. {data_files[:8]}")
        picked = [f for f in data_files if is_text.search(f) and "image" not in f and "video" not in f]
        if not picked:
            continue
        try:
            frames = []
            for f in picked:
                print("  downloading", f)
                frames.append(_read_any(hf_hub_download(REPO, f, repo_type="dataset", revision=rev)))
            df = pd.concat(frames, ignore_index=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{rev}] failed to read files: {e}")
            continue
        if all(c in df.columns for c in COLS):
            return df
        print(f"[{rev}] unexpected columns {list(df.columns)[:12]}; trying next source")
    print("Falling back to datasets.load_dataset(split='text') (may download every split)")
    from datasets import load_dataset
    return load_dataset(REPO, split="text").to_pandas()


# --------------------------------------------------------------- synthetic
def make_synthetic(n_tasks=260, seed=0):
    """Fake runs in the real schema, with a learnable *relational* signal:
    the decisive step mentions a year that contradicts the task."""
    rng = random.Random(seed)
    fws = {"alfagent": "stepnum", "smolagents": "smol", "magentic": "multi",
           "synth_chat": "multi", "autogen": "multi", "camel": "multi", "agentverse": "stepnum", "synth_plan": "smol"}
    bms = ["gaia", "math", "tablebench", "dsqa"]
    agents = ["Orchestrator", "WebSurfer", "Coder", "ComputerTerminal"]
    rows = []
    for t in range(n_tasks):
        fw = rng.choice(list(fws))
        bm = rng.choice(bms)
        year = rng.choice([2019, 2020, 2021, 2022, 2023])
        query = f"Task {t}: find the {bm} value for year {year} and report growth."
        for v in range(rng.randint(1, 4)):  # several injected variants per seed task
            T = rng.randint(4, 18)
            k = rng.randint(0, T - 1)
            steps, style = [], fws[fw]
            steps.append({"kind": "user", "content": query})
            if style == "smol":
                py = year - 1 if k == 0 else year
                steps.append({"kind": "planning", "plan": f"Plan: search for {py} data then compute."})
            for i in range(T if style != "smol" else T - 1):
                y = year if (i != k - (style == "smol")) else year - 1
                txt = rng.choice(["Looking up", "Retrieved", "Checking", "Computing from"]) + f" the {y} report."
                obs = "Execution logs: ok" if rng.random() > 0.2 else "Error: timeout while fetching"
                if style == "stepnum":
                    steps.append({"kind": "action", "step_number": i + 1, "reasoning": txt,
                                  "action": "go", "observation": obs, "is_final_answer": i == T - 1})
                elif style == "smol":
                    steps.append({"kind": "action", "step_number": i + 1, "reasoning": "Thought: " + txt,
                                  "code": "web_search()", "observation": obs,
                                  "observation_images": [], "error": None if "ok" in obs else {"type": "T", "message": obs},
                                  "is_final_answer": i == T - 2})
                else:
                    steps.append({"kind": "message", "name": rng.choice(agents), "content": txt + " " + obs})
            if style == "stepnum":
                gt_step, gt_agent = k + 1, None
            elif style == "smol":
                gt_step, gt_agent = k, None        # 0 = the planning step
            else:
                gt_step, gt_agent = k, steps[1 + k]["name"]  # 0-based over non-prompt entries
            rows.append({"id": f"{bm}_{fw}_{t:04d}_{v}", "framework": fw, "benchmark": bm,
                         "task": json.dumps({"query": query, "answer": "x"}),
                         "trajectory": json.dumps(steps),
                         "ground_truth": json.dumps({"agent": gt_agent, "step": gt_step,
                                                     "mode": rng.choice(["R.1", "R.2", "A.4", "PL.1", "V.1"])}),
                         "extras": "{}"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    df = make_synthetic() if a.synthetic else download_real()
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        print("Unexpected columns:", list(df.columns), "missing:", missing)
        sys.exit(1)
    df = df[COLS].copy()
    df.to_pickle(RAW)
    print(f"Saved {len(df):,} rows to {RAW}")
    print(df.framework.value_counts().to_string())
    # print one record's step keys so the schema can be checked by eye
    for fw, g in df.groupby("framework"):
        traj = loadj(g.iloc[0].trajectory)
        kinds = {}
        for e in traj if isinstance(traj, list) else []:
            if isinstance(e, dict):
                kinds.setdefault(str(e.get("kind")), set()).update(e.keys())
        print(f"  {fw:14s} gt={g.iloc[0].ground_truth}  step keys by kind: "
              + "; ".join(f"{k}: {sorted(v)}" for k, v in kinds.items()))


if __name__ == "__main__":
    main()
