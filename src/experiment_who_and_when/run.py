"""Experiment. Models fit on planted Who&When Pro errors, scored on human-labeled Who&When traces.

The main pipeline does not call this. Train, validation, and test stay on Who&When Pro.

    --stage data       Raw parquet → Native data/who_and_when/runs.pkl and steps.pkl
    --stage features   data/who_and_when/sentence_vectors.npz
    --stage score      outputs/03_fit/scores/who_and_when/ from data/models/

Then: python src/write_top1_report.py --split who_and_when
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse

from experiment_who_and_when.load_and_score import data_in, score_fitted, score_neural, sentence_vectors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["data", "features", "score"])
    stage = ap.parse_args().stage

    if stage == "data":
        # Raw parquet → Native runs.pkl and steps.pkl. No model is loaded.
        print("Who&When data in. Not fitting.")
        data_in()

    elif stage == "features":
        # Frozen encoder → sentence_vectors.npz. Still no model.
        print("Who&When features. Not fitting.")
        sentence_vectors()

    else:
        # Apply every saved Pro model. Rules through TF-IDF, then the two neural nets.
        print("Who&When score. The Pro models stay as they were fit.")
        score_fitted()
        score_neural()


if __name__ == "__main__":
    main()
