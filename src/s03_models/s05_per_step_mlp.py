"""Step 3. Per-step MLP. One training row is one Native run. Target: label_idx.

Reads: Who&When Pro Native runs.pkl, steps.pkl, and sentence_vectors.npz.
Features: the same 782 numbers as the hierarchical transformer.
Writes: data/models/per_step_mlp_s<seed>.pt and outputs/03_fit/scores/<split>/per_step_mlp_s<seed>.pkl.
context=False in helpers/s03_models_neural.py: a step does not see the other steps.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    # The training loop is helpers/s03_models_neural.py. This file only picks the model.
    # context=False there: a step does not see the other steps. Target is label_idx.
    sys.argv = [sys.argv[0], "--models", "per_step_mlp", *sys.argv[1:]]
    from helpers.s03_models_neural import main as train
    train()


if __name__ == "__main__":
    main()
