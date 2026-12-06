"""Step 3. Hierarchical transformer. One training row is one Native run. Target: label_idx.

Reads: Who&When Pro Native runs.pkl, steps.pkl, and sentence_vectors.npz.
Features: the same 782 numbers as the per-step MLP.
Writes: data/models/hierarchical_transformer_s<seed>.pt and outputs/03_fit/scores/<split>/hierarchical_transformer_s<seed>.pkl.
context=True in helpers/s03_models_neural.py: a step can see the other steps.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    # Same training loop as the per-step MLP. This file only picks the model.
    # context=True there: a step can see the other steps. Target is label_idx.
    sys.argv = [sys.argv[0], "--models", "hierarchical_transformer", *sys.argv[1:]]
    from helpers.s03_models_neural import main as train
    train()


if __name__ == "__main__":
    main()
