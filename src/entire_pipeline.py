"""Run order. Who&When Pro only. The human-label experiment is src/experiment_who_and_when/ and is not called here.

    1 data in     s01_data_in/         Raw log → Native runs.pkl and steps.pkl
    2 fit         s03_models/s01–s04   train on train, choose on validation
    3 report      write_top1_report.py validation table, for choosing a setting

Each fit script builds its own features. The test is a later command:
python src/write_top1_report.py --split test
Fit already saves the test scores, without using the test labels.
Held-out magentic-one and Who&When are further tests, not the test split.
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
    
    # Fit. Train fits the weights. Validation one-guess accuracy picks the setting.
    # Each script builds its own features and writes scores for test and heldout_framework.
    run("s03_models/s01_rules.py", [])                  # not trained
    run("s03_models/s02_logistic_regression.py", [])    # chooses C
    run("s03_models/s03_lightgbm_rank.py", [])          # chooses num_leaves
    run("s03_models/s04_tfidf.py", [])                  # word list fit on train

    # Validation report. The test split is a later command.
    run("write_top1_report.py", [])

if __name__ == "__main__":
    main()
