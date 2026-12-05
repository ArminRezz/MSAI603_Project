"""Step 4: encode every step (and every task query) once with a frozen sentence
encoder and cache the vectors in data/embeddings.npz.

    python src/s04_embed.py [--model sentence-transformers/all-MiniLM-L6-v2]

On an M-series Mac this uses the GPU through MPS.
"""
import argparse
import time

import numpy as np
import torch

from common import EMB, load_runs_steps


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    runs, steps = load_runs_steps()
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    dev = pick_device()
    enc = SentenceTransformer(a.model, device=dev)
    print(f"Encoder {a.model} on {dev}; max_seq_length={enc.max_seq_length}")

    texts = (steps.agent + " | " + steps.kind + " | " + steps.etext).tolist()
    t0 = time.time()
    E = enc.encode(texts, batch_size=a.batch, show_progress_bar=True,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
    print(f"{len(texts):,} steps encoded in {time.time() - t0:.0f}s")
    Q = enc.encode(runs["query"].str.slice(0, 3000).tolist(), batch_size=a.batch, show_progress_bar=True,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
    np.savez(EMB, step_emb=E, step_run=steps.run_id.to_numpy().astype(str), step_idx=steps.idx.to_numpy(),
             task_emb=Q, task_run=runs.index.to_numpy().astype(str), model=np.array(a.model))
    print(f"Saved {EMB} (steps {E.shape}, tasks {Q.shape})")


if __name__ == "__main__":
    main()
