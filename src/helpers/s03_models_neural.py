"""The network for s05_per_step_mlp.py and s06_hierarchical_transformer.py.

Reads: Who&When Pro Native runs.pkl, steps.pkl, and sentence_vectors.npz.
Target: label_idx. Training stops on validation top-1.
context=False is the MLP. context=True is the hierarchical transformer.
"""

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers.s03_models_encode import pick_device
from helpers.s03_models_scoring import eval_preds
from helpers.s03_models_tables import load_runs_steps, save_preds
from shared_paths import PRO_SENTENCE_VECTORS, EVAL_SPLITS, SAVED_MODELS, FIT_DIR

MAX_T = 512
META = ["rel_pos", "log_T", "is_first", "is_last", "log_chars", "err_field", "err_text",
        "is_final", "has_code", "handoff", "overlap"]


def prepare(runs, steps):
    saved = np.load(PRO_SENTENCE_VECTORS)
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    same_count = len(steps) == len(saved["step_run"])
    same_run = (steps.run_id.to_numpy().astype(str) == saved["step_run"]).all()
    same_index = (steps.idx.to_numpy() == saved["step_idx"]).all()
    assert same_count and same_run and same_index, (
        "embeddings out of date: rerun s02_feature_creation/s05_sentence_vectors.py"
    )
    step_vectors = saved["step_emb"].astype(np.float32)
    question_vectors = {}
    for run_id, vector in zip(saved["task_run"], saved["task_emb"].astype(np.float32)):
        question_vectors[run_id] = vector

    agents, kinds = vocab(steps)
    data = make_items(runs, steps, step_vectors, question_vectors, agents, kinds)
    return data, agents, kinds, step_vectors.shape[1]


def vocab(steps):
    train_steps = steps[steps.split == "train"]
    agent_names = ["<pad>", "<other>"] + train_steps.agent.value_counts().head(50).index.tolist()
    kind_names = ["<pad>", "<other>"] + train_steps.kind.value_counts().head(20).index.tolist()
    return agent_names, kind_names


def make_items(runs, steps, step_vectors, question_vectors, agents, kinds, max_pos=MAX_T - 1):
    """One dict per run. steps must be in the same order as step_vectors. max_pos caps the position id."""
    # The 11 step fields that sit next to the sentence vector. idx is the position id instead.
    steps = steps.copy()
    steps["log_T"] = np.log1p(steps["T"]) / 5.0
    steps["is_first"] = (steps.idx == 0).astype(float)
    steps["is_last"] = (steps.idx == steps["T"] - 1).astype(float)
    steps["log_chars"] = np.log1p(steps.n_chars) / 10.0
    meta = steps[META].to_numpy(np.float32)

    agent_to_id = {name: index for index, name in enumerate(agents)}
    kind_to_id = {name: index for index, name in enumerate(kinds)}
    agent_ids = steps.agent.map(agent_to_id).fillna(1).astype(int).to_numpy()
    kind_ids = steps.kind.map(kind_to_id).fillna(1).astype(int).to_numpy()

    data = {}
    grouped = steps.groupby("run_id", sort=False)
    for run_id, row_indexes in grouped.indices.items():
        kept = np.sort(row_indexes)[:MAX_T]
        run = runs.loc[run_id]
        positions = np.minimum(steps.idx.to_numpy()[kept], max_pos)
        data[run_id] = {
            "rid": run_id,
            "split": run["split"],
            "label": int(run["label_idx"]),
            "E": step_vectors[kept],
            "M": meta[kept],
            "A": agent_ids[kept],
            "K": kind_ids[kept],
            "P": positions,
            "Q": question_vectors[str(run_id)],
        }
    return data


def collate(batch, dev):
    """Pad a batch of runs out to the longest run. Padding is masked, so it is not a step."""
    batch_size = len(batch)
    longest = max(len(one["E"]) for one in batch)
    vector_dim = batch[0]["E"].shape[1]
    meta_dim = batch[0]["M"].shape[1]

    vectors = np.zeros((batch_size, longest, vector_dim), np.float32)
    meta = np.zeros((batch_size, longest, meta_dim), np.float32)
    agents = np.zeros((batch_size, longest), np.int64)
    kinds = np.zeros((batch_size, longest), np.int64)
    positions = np.zeros((batch_size, longest), np.int64)
    mask = np.zeros((batch_size, longest), bool)

    for i, one in enumerate(batch):
        n = len(one["E"])
        vectors[i, :n] = one["E"]
        meta[i, :n] = one["M"]
        agents[i, :n] = one["A"]
        kinds[i, :n] = one["K"]
        positions[i, :n] = one["P"]
        mask[i, :n] = True

    questions = np.stack([one["Q"] for one in batch])
    # A label past a truncated run is clipped to the last step that was kept.
    labels = np.array([min(one["label"], len(one["E"]) - 1) for one in batch])

    def to_device(array):
        return torch.from_numpy(array).to(dev)

    return (
        to_device(vectors), to_device(questions), to_device(meta),
        to_device(agents), to_device(kinds), to_device(positions),
        to_device(mask), to_device(labels),
    )


class Attributor(nn.Module):
    def __init__(self, d_in, n_meta, n_agent, n_kind, context=True, d=256, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.context = context
        self.step_proj = nn.Linear(d_in, d)
        self.task_proj = nn.Linear(d_in, d)
        self.meta = nn.Linear(n_meta, d)
        self.agent = nn.Embedding(n_agent, d)
        self.kind = nn.Embedding(n_kind, d)
        self.pos = nn.Embedding(MAX_T, d)
        self.task_type = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        if context:
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True,
                                               activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        else:  # same depth, but each step is processed on its own
            self.enc = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(),
                                                    nn.Dropout(drop), nn.Linear(4 * d, d)) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, step_vectors, question, step_fields, agent_ids, kind_ids, positions, mask):
        # One vector per step: sentence vector, step facts, agent, kind, position.
        each_step = (
            self.step_proj(step_vectors)
            + self.meta(step_fields)
            + self.agent(agent_ids)
            + self.kind(kind_ids)
            + self.pos(positions)
        )
        question_token = self.task_proj(question) + self.task_type
        if self.context:
            # Hierarchical transformer. The question is an extra token. Steps can attend to each other.
            with_question = torch.cat([question_token[:, None], each_step], 1)
            question_is_real = torch.ones_like(mask[:, :1])
            keep = torch.cat([question_is_real, mask], 1)
            mixed = self.enc(self.drop(self.norm(with_question)), src_key_padding_mask=~keep)
            each_step = mixed[:, 1:]
        else:
            # Per-step MLP. The question is added, but a step never sees the other steps.
            each_step = self.drop(self.norm(each_step + question_token[:, None]))
            for block in self.enc:
                each_step = each_step + block(each_step)
        scores = self.head(each_step).squeeze(-1)
        return scores.masked_fill(~mask, -1e4)


def train_epoch(model, optimizer, train_items, device, batch_size, rng):
    """One pass over the training runs. The loss says the highest score should be on label_idx."""
    model.train()
    total_loss = 0.0
    order = rng.permutation(len(train_items))
    for start in range(0, len(train_items), batch_size):
        batch = [train_items[i] for i in order[start:start + batch_size]]
        vectors, questions, meta, agent_ids, kind_ids, positions, mask, labels = collate(batch, device)
        scores = model(vectors, questions, meta, agent_ids, kind_ids, positions, mask)
        loss = F.cross_entropy(scores, labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss


def predict(model, items, dev, bs=64):
    # One score array per run, same length as the steps that were kept.
    model.eval()
    scores_by_run = {}
    with torch.no_grad():
        for start in range(0, len(items), bs):
            batch = items[start:start + bs]
            step_vectors, question, step_fields, agent_ids, kind_ids, positions, mask, _labels = collate(batch, dev)
            scores = model(step_vectors, question, step_fields, agent_ids, kind_ids, positions, mask)
            scores = scores.float().cpu().numpy()
            for index, one_run in enumerate(batch):
                step_count = len(one_run["E"])
                scores_by_run[one_run["rid"]] = scores[index, :step_count]
    return scores_by_run


# Checkpoints saved before the rename still say transformer / mlp_nocontext inside the file.
def canonical(name):
    return {"transformer": "hierarchical_transformer", "mlp_nocontext": "per_step_mlp"}.get(name, name)


def load_model(path, dev):
    """A saved checkpoint as a ready model, plus the checkpoint dict."""
    c = torch.load(path, map_location=dev, weights_only=False)
    a = c["args"]
    c["name"] = canonical(c["name"])
    net = Attributor(c["dims"][0], len(META), c["dims"][1], c["dims"][2],
                     context=c["name"] == "hierarchical_transformer",
                     d=a["d"], layers=a["layers"], heads=a["heads"], drop=a["dropout"]).to(dev)
    net.load_state_dict(c["state"])
    return net, c


def save_checkpoint(name, seed, best_state, dims, agents, kinds, args, train_items):
    longest_trained_position = int(max(item["P"].max() for item in train_items))
    torch.save({
        "name": name, "seed": seed, "state": best_state, "dims": dims,
        "agents": agents, "kinds": kinds, "args": vars(args),
        "max_train_pos": longest_trained_position,
    }, SAVED_MODELS / f"{name}_s{seed}.pt")


def save_scores_for_each_split(name, seed, model, data, device):
    for split in EVAL_SPLITS:
        items = [item for item in data.values() if item["split"] == split]
        if items:
            save_preds(f"{name}_s{seed}", split, predict(model, items, device))


def train_one(name, seed, data, dims, runs, dev, a, agents, kinds):
    """Fit one seed. Stop when validation top-1 has not improved for a.patience epochs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in, n_agent, n_kind = dims
    sees_other_steps = name == "hierarchical_transformer"
    model = Attributor(d_in, len(META), n_agent, n_kind, context=sees_other_steps,
                       d=a.d, layers=a.layers, heads=a.heads, drop=a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    # Train only on runs whose labeled step was not cut off by MAX_T.
    train_items = [v for v in data.values() if v["split"] == "train" and v["label"] < MAX_T]
    validation_items = [v for v in data.values() if v["split"] == "validation"]
    validation_runs = runs[runs.split == "validation"]

    best_top1 = -1.0
    best_state = None
    epochs_without_improvement = 0
    history = []
    rng = np.random.default_rng(seed)

    for epoch in range(a.epochs):
        started = time.time()
        total_loss = train_epoch(model, opt, train_items, dev, a.batch, rng)

        # Keep the checkpoint with the best validation one-guess accuracy. Test is not used here.
        scores = predict(model, validation_items, dev)
        top1 = eval_preds(scores, validation_runs).top1.mean()
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(train_items),
            "validation_top1": top1,
            "sec": time.time() - started,
        })
        print(f"  [{name} s{seed}] epoch {epoch:2d} loss {total_loss / len(train_items):.3f} val top-1 {top1:.3f} ({time.time() - started:.1f}s)")
        if top1 > best_top1:
            best_top1 = top1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= a.patience:
                break

    model.load_state_dict(best_state)
    save_checkpoint(name, seed, best_state, dims, agents, kinds, a, train_items)

    # Write scores for validation, test, and the held-out half. This does not look at test labels.
    save_scores_for_each_split(name, seed, model, data, dev)

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "model": name, "seed": seed, "best_val_top1": best_top1,
        "epochs_run": len(history), "params": n_params, "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["hierarchical_transformer", "per_step_mlp"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    a = ap.parse_args()

    dev = pick_device()
    print("device:", dev)
    runs, steps = load_runs_steps()  # data/whowhen_pro/runs.pkl, data/whowhen_pro/steps.pkl
    data, agents, kinds, d_in = prepare(runs, steps)
    n_agent, n_kind = len(agents), len(kinds)
    long_runs = int((runs["T"] > MAX_T).sum())
    if long_runs:
        print(f"note: {long_runs} runs longer than {MAX_T} steps were truncated")
    # Same features. Validation top-1 stops training. Test is not used here.
    logs = []
    for name in a.models:
        for seed in a.seeds:
            logs.append(train_one(name, seed, data, (d_in, n_agent, n_kind), runs, dev, a, agents, kinds))
    path = FIT_DIR / "neural_training_log.json"
    prev = json.loads(path.read_text()).get("runs", []) if path.exists() else []
    trained = set(a.models)
    logs = [r for r in prev if r.get("model") not in trained] + logs
    summary = pd.DataFrame([{k: v for k, v in l.items() if k != "history"} for l in logs])
    print(summary.to_string(index=False))
    path.write_text(json.dumps({"args": vars(a), "runs": logs}, indent=1, default=float))
