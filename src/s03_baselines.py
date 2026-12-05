"""Step 3: heuristic baselines, per-step feature models and the injection-artifact probe.

Models written to outputs/preds/:
  random, last_step, first_step, first_error, position_prior   (heuristics)
  logreg            logistic regression on hand-built step features
  lightgbm_rank     LightGBM with the LambdaRank objective, runs as query groups
  tfidf_step        text-only per-step classifier (also the injection-artifact probe)

Hyperparameters are chosen on validation only.
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import EVAL_SPLITS, MODELS, OUT, eval_preds, load_runs_steps, run_scores, save_preds

SPLITS = ["train", "val", "test", "heldout_fw"]


def build_features(steps, agent_vocab, kind_vocab):
    X = pd.DataFrame({
        "rel_pos": steps.rel_pos, "idx": steps.idx, "log_T": np.log1p(steps["T"]),
        "is_first": (steps.idx == 0).astype(int), "is_last": (steps.idx == steps["T"] - 1).astype(int),
        "log_chars": np.log1p(steps.n_chars), "err_field": steps.err_field, "err_text": steps.err_text,
        "is_final": steps.is_final, "has_code": steps.has_code, "handoff": steps.handoff,
        "overlap": steps.overlap,
    }, index=steps.index)
    for a in agent_vocab:
        X[f"agent={a}"] = (steps.agent == a).astype(int)
    for k in kind_vocab:
        X[f"kind={k}"] = (steps.kind == k).astype(int)
    return X.astype(float)


def heuristic_scores(steps, dens):
    st = steps.copy()
    st["random"] = 0.0
    st["last_step"] = st.idx.astype(float)
    st["first_step"] = -st.idx.astype(float)
    any_err = st.groupby("run_id").err_field.transform("max") + st.groupby("run_id").err_text.transform("max")
    is_err = ((st.err_field + st.err_text) > 0).astype(float)
    st["first_error"] = np.where(any_err > 0, is_err * 1e6 - st.idx, st.idx)
    st["position_prior"] = dens[np.clip((st.rel_pos * 10).astype(int), 0, 9)]
    return {m: run_scores(st, m) for m in ["random", "last_step", "first_step", "first_error", "position_prior"]}


def top1(preds, runs):
    return eval_preds(preds, runs).top1.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-splits", nargs="+", default=["val"],
                    help="splits whose probe AUROC is computed; add test/heldout_fw only for the final report")
    a = ap.parse_args()
    runs, steps = load_runs_steps()
    steps = steps.sort_values(["run_id", "idx"]).reset_index(drop=True)
    S = {s: steps[steps.split == s] for s in SPLITS}
    R = {s: runs[runs.split == s] for s in SPLITS}
    log = {}

    # ------------------------------------------------ heuristics
    train_rel = (R["train"].label_idx / (R["train"]["T"] - 1).clip(lower=1)).to_numpy()
    hist, edges = np.histogram(train_rel, bins=10, range=(0, 1))
    dens = hist / hist.sum()
    for s in EVAL_SPLITS:
        st = S[s].copy()
        if st.empty:
            continue
        for m, p in heuristic_scores(st, dens).items():
            save_preds(m, s, p)

    # ------------------------------------------------ feature models
    agent_vocab = S["train"].agent.value_counts().head(30).index.tolist()
    kind_vocab = S["train"].kind.value_counts().head(10).index.tolist()
    X = {s: build_features(S[s], agent_vocab, kind_vocab) for s in SPLITS}
    y_tr = S["train"].label.to_numpy()

    # logistic regression (scores each step on its own)
    sc = StandardScaler().fit(X["train"])
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(sc.transform(X["train"]), y_tr)
        st = S["val"].assign(score=lr.decision_function(sc.transform(X["val"])))
        acc = top1(run_scores(st, "score"), R["val"])
        print(f"logreg C={C}: val top-1 {acc:.3f}")
        if best is None or acc > best[0]:
            best = (acc, C, lr)
    fitted = {"agent_vocab": agent_vocab, "kind_vocab": kind_vocab, "position_density": dens, "scaler": sc, "logreg": best[2]}
    log["logreg"] = {"C": best[1], "val_top1": best[0]}
    for s in EVAL_SPLITS:
        if len(X[s]):
            save_preds("logreg", s, run_scores(S[s].assign(score=best[2].decision_function(sc.transform(X[s]))), "score"))
    coefs = pd.Series(best[2].coef_[0], index=X["train"].columns).sort_values()
    coefs.to_csv(OUT / "logreg_coefficients.csv")

    # LightGBM LambdaRank (falls back to pointwise sklearn GBDT if lightgbm is missing)
    try:
        import lightgbm as lgb
        g_tr = S["train"].groupby("run_id", sort=False).size().to_numpy()
        g_va = S["val"].groupby("run_id", sort=False).size().to_numpy()
        best = None
        for leaves in [15, 31, 63]:
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=1000, learning_rate=0.03,
                               num_leaves=leaves, min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=0, verbose=-1)
            m.fit(X["train"], y_tr, group=g_tr, eval_set=[(X["val"], S["val"].label.to_numpy())],
                  eval_group=[g_va], eval_at=[1, 3],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            acc = top1(run_scores(S["val"].assign(score=m.predict(X["val"])), "score"), R["val"])
            print(f"lightgbm leaves={leaves} iters={m.best_iteration_}: val top-1 {acc:.3f}")
            if best is None or acc > best[0]:
                best = (acc, leaves, m)
        name, model = "lightgbm_rank", best[2]
        log[name] = {"num_leaves": best[1], "iters": int(best[2].best_iteration_), "val_top1": best[0]}
        imp = pd.Series(model.booster_.feature_importance("gain"), index=X["train"].columns).sort_values(ascending=False)
        imp.to_csv(OUT / "lightgbm_feature_importance.csv")
        predict = model.predict
    except (ImportError, OSError) as e:
        from sklearn.ensemble import HistGradientBoostingClassifier
        print(f"lightgbm unavailable ({e}) -> using sklearn HistGradientBoosting (pointwise) instead")
        model = HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0).fit(X["train"], y_tr)
        name = "gbdt_pointwise"
        predict = lambda Z: model.predict_proba(Z)[:, 1]  # noqa: E731
        log[name] = {"val_top1": top1(run_scores(S["val"].assign(score=predict(X["val"])), "score"), R["val"])}
    fitted["tree_name"], fitted["tree"] = name, model
    for s in EVAL_SPLITS:
        if len(X[s]):
            save_preds(name, s, run_scores(S[s].assign(score=predict(X[s])), "score"))

    # ------------------------------------------------ injection-artifact probe
    # Can the injected (decisive) step be recognised from its own text alone, with no context?
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True)
    Xt = vec.fit_transform(S["train"].text)
    probe = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(Xt, y_tr)
    fitted["tfidf"], fitted["tfidf_lr"] = vec, probe
    with open(MODELS / "feature_models.pkl", "wb") as f:
        pickle.dump(fitted, f)
    res = {}
    for s in EVAL_SPLITS:
        if S[s].empty:
            continue
        p = probe.decision_function(vec.transform(S[s].text))
        save_preds("tfidf_step", s, run_scores(S[s].assign(score=p), "score"))
        if s not in a.probe_splits:
            continue
        res[s] = {"auroc_all_steps": roc_auc_score(S[s].label, p)}
        # same-kind comparison: injected step vs other steps of the same kind
        st = S[s].assign(p=p)
        k = st.loc[st.label == 1, "kind"].mode().iloc[0]
        sk = st[st.kind == k]
        res[s][f"auroc_same_kind({k})"] = roc_auc_score(sk.label, sk.p)
        res[s]["auroc_by_framework"] = {
            fw: round(roc_auc_score(g.label, g.p), 3) for fw, g in st.groupby("framework") if g.label.nunique() == 2}
    top_terms = pd.Series(probe.coef_[0], index=vec.get_feature_names_out()).sort_values(ascending=False)
    res["top_terms_for_injected"] = top_terms.head(25).index.tolist()
    log["artifact_probe"] = res
    print(f"artifact probe ({time.time() - t0:.0f}s):", json.dumps({k: v for k, v in res.items() if k != "top_terms_for_injected"}, indent=1))
    print("terms most indicative of the injected step:", res["top_terms_for_injected"][:15])
    (OUT / "baselines_log.json").write_text(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main()
