"""Step 3. LightGBM ranker. One training row is one Native step. Target: label.

Reads: Who&When Pro Native runs.pkl and steps.pkl.
Features: the same 52 columns as logistic regression.
Writes: outputs/03_fit/scores/<split>/lightgbm_rank.pkl. num_leaves is chosen on validation top-1.
Steps from one run are grouped so the tree ranks them against each other.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from helpers.s03_models_scoring import eval_preds
from helpers.s03_models_tables import load_tables, run_scores, save_fitted, save_preds
from s02_feature_creation.s03_step_facts import step_facts
from shared_paths import EVAL_SPLITS, FIT_DIR


def one_guess_accuracy(scores_by_run, runs):
    return eval_preds(scores_by_run, runs).top1.mean()


def steps_per_run(steps_in_split):
    """How many steps are in each run. The ranker compares steps inside a run, not across runs."""
    return steps_in_split.groupby("run_id", sort=False).size().to_numpy()


def fit_ranker(features, steps, runs, train_labels):
    """Try three tree sizes. Keep the one with the highest validation one-guess accuracy."""
    import lightgbm as lgb
    train_group_sizes = steps_per_run(steps["train"])
    validation_group_sizes = steps_per_run(steps["validation"])
    best_accuracy = None
    best_leaves = None
    best_model = None
    for leaves in [15, 31, 63]:
        model = lgb.LGBMRanker(objective="lambdarank", n_estimators=1000, learning_rate=0.03,
                                num_leaves=leaves, min_child_samples=20, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, random_state=0, verbose=-1)
        model.fit(features["train"], train_labels, group=train_group_sizes,
                  eval_set=[(features["validation"], steps["validation"].label.to_numpy())],
                  eval_group=[validation_group_sizes], eval_at=[1, 3],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        validation_steps = steps["validation"].assign(score=model.predict(features["validation"]))
        accuracy = one_guess_accuracy(run_scores(validation_steps, "score"), runs["validation"])
        print(f"lightgbm leaves={leaves} iters={model.best_iteration_}: val top-1 {accuracy:.3f}")
        if best_accuracy is None or accuracy > best_accuracy:
            best_accuracy = accuracy
            best_leaves = leaves
            best_model = model
    training_log = {
        "num_leaves": best_leaves,
        "iters": int(best_model.best_iteration_),
        "validation_top1": best_accuracy,
    }
    importance = pd.Series(best_model.booster_.feature_importance("gain"), index=features["train"].columns)
    importance.sort_values(ascending=False).to_csv(FIT_DIR / "lightgbm_feature_importance.csv")
    return "lightgbm_rank", best_model, training_log, best_model.predict


def fit_plain_tree(features, steps, runs, train_labels):
    """LightGBM did not import. Fit a plain tree on the same columns and the same label."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0)
    model.fit(features["train"], train_labels)

    def predict(feature_rows):
        return model.predict_proba(feature_rows)[:, 1]

    validation_steps = steps["validation"].assign(score=predict(features["validation"]))
    training_log = {"validation_top1": one_guess_accuracy(run_scores(validation_steps, "score"), runs["validation"])}
    return "gbdt_pointwise", model, training_log, predict


def save_scores_for_each_split(name, predict, features, steps):
    """Score validation, test, and the held-out half. Test labels do not choose the tree size."""
    for split_name in EVAL_SPLITS:
        if len(features[split_name]) == 0:
            continue
        steps_with_scores = steps[split_name].assign(score=predict(features[split_name]))
        save_preds(name, split_name, run_scores(steps_with_scores, "score"))


def main():
    # Same 52 columns as logistic regression. One training row is one step. Target is label.
    steps, runs = load_tables()
    features, agent_names, kind_names = step_facts(steps)
    train_labels = steps["train"].label.to_numpy()
    try:
        name, model, training_log, predict = fit_ranker(features, steps, runs, train_labels)
    except (ImportError, OSError) as error:
        print(f"lightgbm unavailable ({error}) -> using sklearn HistGradientBoosting (pointwise) instead")
        name, model, training_log, predict = fit_plain_tree(features, steps, runs, train_labels)
    save_fitted(
        {"tree_name": name, "tree": model, "agent_vocab": agent_names, "kind_vocab": kind_names},
        name, training_log,
    )
    save_scores_for_each_split(name, predict, features, steps)


if __name__ == "__main__":
    main()
