"""Fair comparison, part 1: shared pieces and the tuning grid.

Protocol: a group-disjoint 15% slice of TRAIN ("dev") is used for tuning and early stopping, so validation is only
used to report. Models fit on the other 85% ("fit"). Final models and predictions for every split: x03_fair_predict.py.

  context        full      transformer, every step sees every step
                 masked    the same network, each step sees only itself and the task token
                 mlp       per-step MLP (task vector added to the step)
  text           short     350 chars per field (as in s04)
                 long      2,000 chars per field, 1,000-char chunks mean-pooled
                 norm      long text after style normalization
  features       all       text + metadata;   nostruct: no length or position information

Writes outputs/experiments/tuning.csv (6 settings per architecture, seed 0, dev top-1).
"""
import itertools
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import s05_neural as N
from common import OUT, eval_preds, fair_parts, load_runs_steps, pick_device

X = OUT / "experiments"
X.mkdir(exist_ok=True)
STRUCT = ["rel_pos", "log_T", "is_first", "is_last", "log_chars", "is_final"]


def style_norm(s):
    """Strip how a step is phrased, keep what it is about."""
    s = s.lower().replace("’", "'")
    s = re.sub(r"\[(?:content|plan|reasoning|thought|action|code|observation|output|tool_actions|error)\]", " ", s)
    s = re.sub(r"(\w)'(?:ll|re|ve|s|d|m|t)\b", r"\1", s)
    w = [x for x in re.findall(r"[a-z0-9_.]+", s) if x not in ENGLISH_STOP_WORDS and x not in STYLE]
    return " ".join(w)


STYLE = {"thought", "ll", "let", "lets", "now", "so", "since", "already", "final", "answer", "boxed", "final_answer",
         "based", "therefore", "thus", "need", "okay", "simply", "directly", "straightforward", "proceed", "don",
         "just", "clearly", "actually", "reasoning", "think", "ve", "re", "keep", "keeps"}


def embed(steps, texts, enc):
    pre = (steps.agent + " | " + steps.kind + " | ").tolist()
    chunks, owner = [], []
    for i, t in enumerate(texts):
        for c in ([t[j:j + 1000] for j in range(0, min(len(t), 8000), 1000)] or [""]):
            chunks.append(pre[i] + c); owner.append(i)
    E = enc.encode(chunks, batch_size=128, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
    out = np.zeros((len(texts), E.shape[1]), np.float32)
    np.add.at(out, owner, E)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-6)


class Net(N.Attributor):
    mode = "full"

    def forward(self, E, Q, M, A, K, P, mask):
        if self.mode == "mlp":
            return super().forward(E, Q, M, A, K, P, mask)
        h = self.step_proj(E) + self.meta(M) + self.agent(A) + self.kind(K) + (0 if self.nopos else self.pos(P))
        x = torch.cat([(self.task_proj(Q) + self.task_type)[:, None], h], 1)
        pad = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        att = None
        if self.mode == "masked":
            n = x.shape[1]
            att = ~torch.eye(n, dtype=torch.bool, device=x.device)
            att[1:, 0] = False        # a step sees itself and the task; the task token sees only itself
        x = self.enc(self.drop(self.norm(x)), mask=att, src_key_padding_mask=~pad)[:, 1:]
        return self.head(x).squeeze(-1).masked_fill(~mask, -1e4)


def make(mode, dims, drop, nopos, dev):
    m = Net(dims[0], len(N.META), dims[1], dims[2], context=mode != "mlp", drop=drop).to(dev)
    m.mode, m.nopos = mode, nopos
    if nopos and mode == "mlp":
        m.pos.weight.data.zero_(); m.pos.weight.requires_grad_(False)
    return m


def items(steps, runs, E, Q, agents, kinds, feat="all", max_pos=N.MAX_T - 1):
    """Model inputs per run (see s05 make_items), tagged with their part; "nostruct" zeroes length/position inputs."""
    d = N.make_items(runs, steps, E, Q, agents, kinds, max_pos=max_pos)
    zero = [N.META.index(c) for c in STRUCT] if feat == "nostruct" else []
    for v in d.values():
        v["part"] = runs.at[v["rid"], "part"]
        if zero:
            v["M"] = v["M"].copy(); v["M"][:, zero] = 0
    return d


def fit(mode, seed, lr, drop, data, dims, runs, dev, nopos=False, epochs=40, patience=6, batch=32):
    """Train on the fit part with early stopping on dev. Returns (best dev top-1, epochs run, model)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(mode, dims, drop, nopos, dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    tr = [v for v in data.values() if v["part"] == "fit"]
    dv = [v for v in data.values() if v["part"] == "dev"]
    rng = np.random.default_rng(seed)
    best, state, bad = -1, None, 0
    for ep in range(epochs):
        model.train(); order = rng.permutation(len(tr))
        for i in range(0, len(tr), batch):
            *inp, y = N.collate([tr[j] for j in order[i:i + batch]], dev)
            loss = F.cross_entropy(model(*inp), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        acc = eval_preds(N.predict(model, dv, dev), runs[runs.part == "dev"]).top1.mean()
        if acc > best:
            best, bad, state = acc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return best, ep + 1, model


def main():
    from sentence_transformers import SentenceTransformer
    dev = pick_device()
    runs, steps = load_runs_steps()
    runs = runs[runs.split.isin(["train", "val"])].copy()
    steps = steps[steps.run_id.isin(runs.index)].sort_values(["run_id", "idx"]).reset_index(drop=True)
    runs["part"] = fair_parts(runs)
    print("parts:", runs.part.value_counts().to_dict())
    assert not set(runs[runs.part == "dev"].group) & set(runs[runs.part == "fit"].group)
    fs = steps[steps.run_id.map(runs.part) == "fit"]
    agents = ["<pad>", "<other>"] + fs.agent.value_counts().head(50).index.tolist()
    kinds = ["<pad>", "<other>"] + fs.kind.value_counts().head(20).index.tolist()
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(dev))
    Q = dict(zip(runs.index, enc.encode(runs["query"].str.slice(0, 3000).tolist(), normalize_embeddings=True, convert_to_numpy=True)))
    tune = []
    for tn, tx in (("short", steps.etext.tolist()), ("long", steps.text.tolist())):
        E = embed(steps, tx, enc)
        data = items(steps, runs, E, Q, agents, kinds)
        dims = (E.shape[1], len(agents), len(kinds))
        for mode in ("full", "masked", "mlp"):
            for lr, drop in itertools.product([1e-4, 3e-4, 1e-3], [0.1, 0.3]):
                t0 = time.time(); b, ep, _ = fit(mode, 0, lr, drop, data, dims, runs, dev)
                tune.append(dict(text=tn, mode=mode, lr=lr, drop=drop, dev_top1=b, epochs=ep))
                print("tune", tn, mode, lr, drop, f"dev {b:.3f} ep {ep} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(tune).to_csv(X / "tuning.csv", index=False)
    print(pd.DataFrame(tune).sort_values("dev_top1", ascending=False).groupby(["text", "mode"]).head(1).to_string(index=False))


if __name__ == "__main__":
    main()
