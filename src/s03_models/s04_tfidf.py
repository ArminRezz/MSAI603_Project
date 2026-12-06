"""Step 3. TF-IDF then logistic regression. One training row is one Native step. Target: label.

Reads: Who&When Pro Native runs.pkl and steps.pkl.
Features: words and word pairs from the step text. The word list is fit on train.
Writes: outputs/03_fit/scores/<split>/tfidf_step.pkl.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from helpers.s03_models_tables import load_tables, run_scores, save_fitted, save_preds
from s02_feature_creation.s04_step_words import step_words
from shared_paths import EVAL_SPLITS


def fit_word_model(train_steps, train_labels):
    """Word list and logistic regression. Fit on training steps only. C stays 1."""
    # Words and word pairs. A word must appear in at least 3 training steps.
    word_list = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True)
    train_word_counts = word_list.fit_transform(step_words(train_steps))
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
    model.fit(train_word_counts, train_labels)
    return word_list, model


def scores_for_steps(word_list, model, steps_in_split):
    """One score per step. The guess for a run is the highest score."""
    word_counts = word_list.transform(step_words(steps_in_split))
    return model.decision_function(word_counts)


def save_split_scores(split_name, steps_in_split, scores):
    steps_with_scores = steps_in_split.assign(score=scores)
    save_preds("tfidf_step", split_name, run_scores(steps_with_scores, "score"))


def word_probe(steps_in_split, scores):
    """Can the words alone tell the planted step from the others?"""
    probe = {"auroc_all_steps": roc_auc_score(steps_in_split.label, scores)}
    steps_with_scores = steps_in_split.assign(p=scores)

    # The kind that the planted steps use most often. Score only those steps.
    most_common_kind = steps_with_scores.loc[steps_with_scores.label == 1, "kind"].mode().iloc[0]
    same_kind = steps_with_scores[steps_with_scores.kind == most_common_kind]
    probe[f"auroc_same_kind({most_common_kind})"] = roc_auc_score(same_kind.label, same_kind.p)

    # One number per agent system, when that system has both a planted step and ordinary steps.
    by_framework = {}
    for framework, group in steps_with_scores.groupby("framework"):
        if group.label.nunique() != 2:
            continue
        by_framework[framework] = round(roc_auc_score(group.label, group.p), 3)
    probe["auroc_by_framework"] = by_framework
    return probe


def words_most_tied_to_the_planted_step(word_list, model):
    term_weights = pd.Series(model.coef_[0], index=word_list.get_feature_names_out())
    strongest = term_weights.sort_values(ascending=False)
    return strongest.head(25).index.tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-splits", nargs="+", default=["validation"],
                        help="splits whose probe AUROC is computed; add test/heldout_framework only for the final report")
    args = parser.parse_args()

    # Native steps. The word list is fit on train text only. Target is label.
    steps, _runs = load_tables()
    started = time.time()
    word_list, model = fit_word_model(steps["train"], steps["train"].label.to_numpy())

    probe = {}
    for split_name in EVAL_SPLITS:
        steps_in_split = steps[split_name]
        if steps_in_split.empty:
            continue
        scores = scores_for_steps(word_list, model, steps_in_split)
        save_split_scores(split_name, steps_in_split, scores)
        if split_name in args.probe_splits:
            probe[split_name] = word_probe(steps_in_split, scores)

    probe["top_terms_for_injected"] = words_most_tied_to_the_planted_step(word_list, model)
    save_fitted({"tfidf": word_list, "tfidf_lr": model}, "artifact_probe", probe)
    probe_without_terms = {key: value for key, value in probe.items() if key != "top_terms_for_injected"}
    print(f"artifact probe ({time.time() - started:.0f}s):", json.dumps(probe_without_terms, indent=1))
    print("terms most indicative of the injected step:", probe["top_terms_for_injected"][:15])


if __name__ == "__main__":
    main()
