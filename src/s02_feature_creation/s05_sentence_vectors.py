"""Sentence vectors from the step text. Not fit on our labels.

Used by the per-step MLP and the hierarchical transformer. Same vectors for both.
Logistic regression, LightGBM, and TF-IDF do not read this file.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import time

import numpy as np

from helpers.s03_models_encode import embed_text, pick_device
from helpers.s03_models_tables import load_runs_steps
from shared_paths import PRO_SENTENCE_VECTORS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    # Native rows. The encoder is frozen: these vectors are features, not a trained model.
    runs, steps = load_runs_steps()
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    dev = str(pick_device())
    enc = SentenceTransformer(a.model, device=dev)
    print(f"Encoder {a.model} on {dev}; max_seq_length={enc.max_seq_length}")

    # One vector per step: agent | kind | short step text.
    texts = embed_text(steps)
    t0 = time.time()
    E = enc.encode(texts, batch_size=a.batch, show_progress_bar=True,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
    print(f"{len(texts):,} steps encoded in {time.time() - t0:.0f}s")
    # One vector per question, first 3000 characters.
    Q = enc.encode(runs["query"].str.slice(0, 3000).tolist(), batch_size=a.batch, show_progress_bar=True,
                   normalize_embeddings=True, convert_to_numpy=True).astype(np.float16)
    # Same row order as steps.pkl, so the neural nets can line the vectors up later.
    np.savez(PRO_SENTENCE_VECTORS, step_emb=E, step_run=steps.run_id.to_numpy().astype(str), step_idx=steps.idx.to_numpy(),
             task_emb=Q, task_run=runs.index.to_numpy().astype(str), model=np.array(a.model))
    print(f"Saved {PRO_SENTENCE_VECTORS} (steps {E.shape}, tasks {Q.shape})")


if __name__ == "__main__":
    main()
