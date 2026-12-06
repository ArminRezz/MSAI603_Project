"""Run order. Who&When Pro only. The human-label experiment is src/experiment_who_and_when/ and is not called here.

    1 data in     s01_data_in/            Raw log → Native runs.pkl and steps.pkl
    2 features    s02_feature_creation/   sentence vectors
    3 fit         s03_models/s01–s06      train on train, choose on validation
    4 report      write_top1_report.py    validation table, for choosing a setting

Step 5 is the test: python src/write_top1_report.py --split test
This file does not run step 5. Step 3 does save the test scores, without using the test labels.
Held-out magentic-one and Who&When are further tests, not step 5.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent


def run(script, args):
    cmd = [sys.executable, str(SRC / script), *args]
    print("\n---", script, " ".join(args))
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    
    # Step 1. Data in. Raw log becomes Native runs.pkl and steps.pkl.
    run("s01_data_in/s02_download_whowhen_pro.py", [])
    run("s01_data_in/s03_build_steps.py", ["--heldout", "--drop", "debate", "--half-heldout", "magentic-one"])
    
    # Step 2. Features. Sentence vectors, written once. Both neural models read this file.
    run("s02_feature_creation/s05_sentence_vectors.py", [])

    # Step 3. Fit. Train fits the weights. Validation one-guess accuracy picks the setting.
    #    Each script also writes score files for test and heldout_framework.
    run("s03_models/s01_rules.py", [])                  # not trained
    run("s03_models/s02_logistic_regression.py", [])    # chooses C
    run("s03_models/s03_lightgbm_rank.py", [])          # chooses num_leaves
    run("s03_models/s04_tfidf.py", [])                  # word list fit on train
    run("s03_models/s05_per_step_mlp.py", [])           # stops on validation accuracy
    run("s03_models/s06_hierarchical_transformer.py", [])  # same, steps can see each other

    # Step 4. Validation report. Step 5, the test, is a later command.
    run("write_top1_report.py", [])

if __name__ == "__main__":
    main()
