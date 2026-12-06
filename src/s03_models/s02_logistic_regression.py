"""Step 3. Logistic regression. One training row is one Native step. Target: label.

Reads: Who&When Pro Native runs.pkl and steps.pkl.
Features: 52 columns from s02_step_facts.py.
Writes: outputs/03_fit/scores/<split>/logreg.pkl. C is chosen on validation top-1.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from helpers.s03_models_scoring import eval_preds
from helpers.s03_models_tables import load_tables, run_scores, save_fitted, save_preds
from s02_feature_creation.s02_step_facts import step_facts
from shared_paths import EVAL_SPLITS, FIT_DIR


def validation_accuracy(model, scaler, features, steps, runs):
    """One-guess accuracy on the validation runs."""
    validation_rows = scaler.transform(features["validation"])
    validation_scores = model.decision_function(validation_rows)
    validation_steps = steps["validation"].assign(score=validation_scores)
    scores_by_run = run_scores(validation_steps, "score")
    return eval_preds(scores_by_run, runs["validation"]).top1.mean()


def choose_regularization(scaler, features, steps, runs, train_labels):
    """Try four values of C. Keep the one with the highest validation one-guess accuracy."""
    train_rows = scaler.transform(features["train"])
    best_accuracy = None
    best_C = None
    best_model = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        model = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        model.fit(train_rows, train_labels)
        accuracy = validation_accuracy(model, scaler, features, steps, runs)
        print(f"logreg C={C}: val top-1 {accuracy:.3f}")
        if best_accuracy is None or accuracy > best_accuracy:
            best_accuracy = accuracy
            best_C = C
            best_model = model
    return best_model, best_C, best_accuracy


def save_scores_for_each_split(model, scaler, features, steps):
    """Score validation, test, and the held-out half. Test labels do not change C."""
    for split_name in EVAL_SPLITS:
        if len(features[split_name]) == 0:
            continue
        split_rows = scaler.transform(features[split_name])
        split_scores = model.decision_function(split_rows)
        steps_with_scores = steps[split_name].assign(score=split_scores)
        save_preds("logreg", split_name, run_scores(steps_with_scores, "score"))


def main():
    # Native runs and steps. One training row is one step. The target is label.
    steps, runs = load_tables()
    features, agent_names, kind_names = step_facts(steps)
    train_labels = steps["train"].label.to_numpy()

    # Fit the scale on train, then reuse it. Validation and test do not change the scale.
    scaler = StandardScaler().fit(features["train"])
    model, chosen_C, validation_top1 = choose_regularization(scaler, features, steps, runs, train_labels)

    save_fitted(
        {"scaler": scaler, "logreg": model, "agent_vocab": agent_names, "kind_vocab": kind_names},
        "logreg", {"C": chosen_C, "validation_top1": validation_top1},
    )
    save_scores_for_each_split(model, scaler, features, steps)
    coefficients = pd.Series(model.coef_[0], index=features["train"].columns).sort_values()
    coefficients.to_csv(FIT_DIR / "logreg_coefficients.csv")


if __name__ == "__main__":
    main()
