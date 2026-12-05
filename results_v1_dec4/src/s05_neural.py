"""Step 5: the main model and its no-context ablation, on the cached step vectors.

  transformer     hierarchical: a task token + all step vectors go through a small
                  transformer, so every step can attend to every other step.
  mlp_nocontext   identical inputs (step vector, task vector, role, position, flags),
                  but each step is scored by a residual MLP that never sees other steps.

The gap between the two isolates what cross-step context adds (the primary question).
Training: listwise cross-entropy over the steps of a run (softmax over steps),
AdamW, early stopping on validation top-1, three seeds.

    python src/s05_neural.py [--seeds 0 1 2] [--models transformer mlp_nocontext]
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

from common import EMB, EVAL_SPLITS, MODELS, OUT, eval_preds, load_runs_steps, pick_device, save_preds

MAX_T = 512
META = ["rel_pos", "log_T", "is_first", "is_last", "log_chars", "err_field", "err_text",
        "is_final", "has_code", "handoff", "overlap"]


# ------------------------------------------------------------------ data
def prepare(runs, steps):
    z = np.load(EMB)
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    assert len(steps) == len(z["step_run"]) and (steps.run_id.to_numpy().astype(str) == z["step_run"]).all() \
        and (steps.idx.to_numpy() == z["step_idx"]).all(), "embeddings out of date: rerun s04_embed.py"
    E = z["step_emb"].astype(np.float32)
    Q = dict(zip(z["task_run"], z["task_emb"].astype(np.float32)))

    agents, kinds = vocab(steps)
    data = make_items(runs, steps, E, Q, agents, kinds)
    return data, agents, kinds, E.shape[1]


def vocab(steps):
    tr = steps[steps.split == "train"]
    return (["<pad>", "<other>"] + tr.agent.value_counts().head(50).index.tolist(),
            ["<pad>", "<other>"] + tr.kind.value_counts().head(20).index.tolist())


def make_items(runs, steps, E, Q, agents, kinds, max_pos=MAX_T - 1):
    """Model inputs per run. steps must be sorted like E; max_pos caps the position embedding."""
    steps = steps.copy()
    steps["log_T"] = np.log1p(steps["T"]) / 5.0
    steps["is_first"] = (steps.idx == 0).astype(float)
    steps["is_last"] = (steps.idx == steps["T"] - 1).astype(float)
    steps["log_chars"] = np.log1p(steps.n_chars) / 10.0
    M = steps[META].to_numpy(np.float32)
    a_id = steps.agent.map({a: i for i, a in enumerate(agents)}).fillna(1).astype(int).to_numpy()
    k_id = steps.kind.map({k: i for i, k in enumerate(kinds)}).fillna(1).astype(int).to_numpy()
    data = {}
    for rid, ix in steps.groupby("run_id", sort=False).indices.items():
        ix = np.sort(ix)[:MAX_T]
        r = runs.loc[rid]
        data[rid] = dict(rid=rid, split=r["split"], label=int(r["label_idx"]),
                         E=E[ix], M=M[ix], A=a_id[ix], K=k_id[ix],
                         P=np.minimum(steps.idx.to_numpy()[ix], max_pos), Q=Q[str(rid)])
    return data


def collate(batch, dev):
    B, T = len(batch), max(len(b["E"]) for b in batch)
    D, m = batch[0]["E"].shape[1], batch[0]["M"].shape[1]
    E = np.zeros((B, T, D), np.float32); M = np.zeros((B, T, m), np.float32)
    A = np.zeros((B, T), np.int64); K = np.zeros((B, T), np.int64); P = np.zeros((B, T), np.int64)
    mask = np.zeros((B, T), bool)
    for i, b in enumerate(batch):
        n = len(b["E"])
        E[i, :n], M[i, :n], A[i, :n], K[i, :n], P[i, :n], mask[i, :n] = b["E"], b["M"], b["A"], b["K"], b["P"], True
    Q = np.stack([b["Q"] for b in batch])
    y = np.array([min(b["label"], len(b["E"]) - 1) for b in batch])
    t = lambda x: torch.from_numpy(x).to(dev)  # noqa: E731
    return t(E), t(Q), t(M), t(A), t(K), t(P), t(mask), t(y)


# ------------------------------------------------------------------ model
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

    def forward(self, E, Q, M, A, K, P, mask):
        h = self.step_proj(E) + self.meta(M) + self.agent(A) + self.kind(K) + self.pos(P)
        q = self.task_proj(Q) + self.task_type
        if self.context:
            x = torch.cat([q[:, None], h], 1)
            m = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
            x = self.enc(self.drop(self.norm(x)), src_key_padding_mask=~m)[:, 1:]
        else:
            x = self.drop(self.norm(h + q[:, None]))   # task info, but no other steps
            for blk in self.enc:
                x = x + blk(x)
        s = self.head(x).squeeze(-1)
        return s.masked_fill(~mask, -1e4)


# ------------------------------------------------------------------ train / eval
def predict(model, items, dev, bs=64):
    model.eval()
    out = {}
    with torch.no_grad():
        for i in range(0, len(items), bs):
            b = items[i:i + bs]
            E, Q, M, A, K, P, mask, _ = collate(b, dev)
            s = model(E, Q, M, A, K, P, mask).float().cpu().numpy()
            for j, it in enumerate(b):
                out[it["rid"]] = s[j, :len(it["E"])]
    return out


def load_model(path, dev):
    """A saved checkpoint (from train_one) as a ready model, plus the checkpoint dict."""
    c = torch.load(path, map_location=dev, weights_only=False)
    a = c["args"]
    net = Attributor(c["dims"][0], len(META), c["dims"][1], c["dims"][2], context=c["name"] == "transformer",
                     d=a["d"], layers=a["layers"], heads=a["heads"], drop=a["dropout"]).to(dev)
    net.load_state_dict(c["state"])
    return net, c


def train_one(name, seed, data, dims, runs, dev, a, agents, kinds):
    torch.manual_seed(seed); np.random.seed(seed)
    d_in, n_agent, n_kind = dims
    model = Attributor(d_in, len(META), n_agent, n_kind, context=(name == "transformer"),
                       d=a.d, layers=a.layers, heads=a.heads, drop=a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    tr = [v for v in data.values() if v["split"] == "train" and v["label"] < MAX_T]
    va = [v for v in data.values() if v["split"] == "val"]
    rv = runs[runs.split == "val"]
    best, best_state, bad, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        order = rng.permutation(len(tr))
        for i in range(0, len(tr), a.batch):
            E, Q, M, A, K, P, mask, y = collate([tr[j] for j in order[i:i + a.batch]], dev)
            loss = F.cross_entropy(model(E, Q, M, A, K, P, mask), y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(y)
        acc = eval_preds(predict(model, va, dev), rv).top1.mean()
        hist.append({"epoch": ep, "train_loss": tot / len(tr), "val_top1": acc, "sec": time.time() - t0})
        print(f"  [{name} s{seed}] epoch {ep:2d} loss {tot / len(tr):.3f} val top-1 {acc:.3f} ({time.time() - t0:.1f}s)")
        if acc > best:
            best, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    torch.save({"name": name, "seed": seed, "state": best_state, "dims": dims, "agents": agents, "kinds": kinds,
                "args": vars(a), "max_train_pos": int(max(v["P"].max() for v in tr))}, MODELS / f"{name}_s{seed}.pt")
    for s in EVAL_SPLITS:
        items = [v for v in data.values() if v["split"] == s]
        if items:
            save_preds(f"{name}_s{seed}", s, predict(model, items, dev))
    n_params = sum(p.numel() for p in model.parameters())
    return {"model": name, "seed": seed, "best_val_top1": best, "epochs_run": len(hist), "params": n_params,
            "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["transformer", "mlp_nocontext"])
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
    runs, steps = load_runs_steps()
    data, agents, kinds, d_in = prepare(runs, steps)
    n_agent, n_kind = len(agents), len(kinds)
    long_runs = int((runs["T"] > MAX_T).sum())
    if long_runs:
        print(f"note: {long_runs} runs longer than {MAX_T} steps were truncated")
    logs = []
    for name in a.models:
        for seed in a.seeds:
            logs.append(train_one(name, seed, data, (d_in, n_agent, n_kind), runs, dev, a, agents, kinds))
    summary = pd.DataFrame([{k: v for k, v in l.items() if k != "history"} for l in logs])
    print(summary.to_string(index=False))
    (OUT / "neural_log.json").write_text(json.dumps({"args": vars(a), "runs": logs}, indent=1, default=float))


if __name__ == "__main__":
    main()
