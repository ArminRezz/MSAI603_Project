"""Fair comparison, final predictions. Retrains the x01 models with the settings x01 chose (fit part only, early
stopping on dev) and SAVES predictions for validation, test, held-out frameworks and Who&When. Nothing but the
fit and dev parts of train is ever used for fitting or tuning, and nothing is scored here except validation, as a check that
training worked. Scoring is done by s06_report.py.

Run x00, x01 and s07 (--stage build) first. Also writes outputs/experiments/tfidf_auroc.csv (validation). Names: full_long_s0, masked_norm_nostruct_s2, tfidf_fit_short, ...
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import s05_neural as N
import x01_experiments as X1
from common import NAT_RUNS, NAT_STEPS, OUT, eval_preds, fair_parts, load_runs_steps, pick_device, run_scores, save_preds

HELD = ["test", "heldout_fw", "natural"]
CONDS = {"short": ("short", "all"), "long": ("long", "all"), "norm": ("norm", "all"),
         "long_nostruct": ("long", "nostruct"), "norm_nostruct": ("norm", "nostruct")}


def main():
    from sentence_transformers import SentenceTransformer
    dev = pick_device()
    runs, steps = load_runs_steps()
    nr, ns = pd.read_pickle(NAT_RUNS), pd.read_pickle(NAT_STEPS)
    key = ["run_id", "idx"]
    # block 0 = train+val exactly as in x01 (same order, so the same embeddings); block 1 = predict-only runs
    r0 = runs[runs.split.isin(["train", "val"])].copy()
    r0["part"] = fair_parts(r0)
    r1 = pd.concat([runs[runs.split.isin(["test", "heldout_fw"])], nr])
    r1["part"] = r1.split
    allr = pd.concat([r0, r1])
    s0 = steps[steps.run_id.isin(r0.index)].sort_values(key).reset_index(drop=True)
    s1 = pd.concat([steps[steps.run_id.isin(r1.index)], ns]).sort_values(key).reset_index(drop=True)
    for s in (s0, s1):
        s["part"] = s.run_id.map(allr.part)
    assert set(s0.part) == {"fit", "dev", "val"} and set(s1.part) == set(HELD)
    assert not (set(r0.group) & set(r1[r1.part != "heldout_fw"].group)), "predict-only task also in train/val"
    texts = [{"short": s.etext.tolist(), "long": s.text.tolist(), "norm": [X1.style_norm(t) for t in s.text]} for s in (s0, s1)]
    Rv = r0[r0.part == "val"]
    fit_rows = (s0.part == "fit").to_numpy()

    # ---- TF-IDF (same settings as x01)
    check, auroc = {}, []
    for tn in texts[0]:
        t0, t1 = (np.array(t[tn], dtype=object) for t in texts)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True)
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(vec.fit_transform(t0[fit_rows]), s0.label[fit_rows])
        for s, t in ((s0, t0), (s1, t1)):
            d = s.assign(s=lr.decision_function(vec.transform(t)))
            for part in ["val"] if s is s0 else HELD:
                save_preds(f"tfidf_fit_{tn}", part, run_scores(d[d.part == part], "s"))
                if part == "val":
                    check[f"tfidf|{tn}"] = eval_preds(run_scores(d[d.part == part], "s"), Rv).top1.mean()
                    dv = d[d.part == "val"]
                    auroc.append(dict(text=tn, val_auroc=roc_auc_score(dv.label, dv.s), val_top1=check[f"tfidf|{tn}"]))
    pd.DataFrame(auroc).to_csv(OUT / "experiments" / "tfidf_auroc.csv", index=False)

    # ---- neural
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(dev))
    embs = [{tn: X1.embed(s, tx, enc) for tn, tx in t.items()} for s, t in ((s0, texts[0]), (s1, texts[1]))]
    Q = {}
    for r in (r0, r1):
        Q.update(zip(r.index, enc.encode(r["query"].str.slice(0, 3000).tolist(), normalize_embeddings=True, convert_to_numpy=True)))
    fs = s0[fit_rows]
    agents = ["<pad>", "<other>"] + fs.agent.value_counts().head(50).index.tolist()
    kinds = ["<pad>", "<other>"] + fs.kind.value_counts().head(20).index.tolist()
    last_pos = int(fs.idx.max())
    print("last position seen in training:", last_pos, "| longest val run:", int(s0[s0.part == "val"].idx.max()))

    tune = pd.read_csv(OUT / "experiments" / "tuning.csv")
    dims = (embs[0]["short"].shape[1], len(agents), len(kinds))
    for tag, (tn, feat) in CONDS.items():
        d0 = X1.items(s0, r0, embs[0][tn], Q, agents, kinds, feat)
        d1 = X1.items(s1, r1, embs[1][tn], Q, agents, kinds, feat, max_pos=last_pos)   # unseen positions use the last seen one
        for mode in ("full", "masked", "mlp"):
            t = tune[(tune.text == ("short" if tn == "short" else "long")) & (tune["mode"] == mode)]
            t = t.sort_values("dev_top1", ascending=False).iloc[0]
            acc = []
            for seed in (0, 1, 2):
                _, _, m = X1.fit(mode, seed, float(t.lr), float(t["drop"]), d0, dims, r0, dev, nopos=feat == "nostruct")
                pv = N.predict(m, [v for v in d0.values() if v["part"] == "val"], dev)
                save_preds(f"{mode}_{tag}_s{seed}", "val", pv)
                acc.append(eval_preds(pv, Rv).top1.mean())
                ph = N.predict(m, list(d1.values()), dev)
                assert all(np.isfinite(v).all() for v in ph.values())
                for part in HELD:
                    save_preds(f"{mode}_{tag}_s{seed}", part, {k: v for k, v in ph.items() if d1[k]["part"] == part})
            check[f"{mode}|{tn}|{feat}"] = np.mean(acc)
            print(mode, tag, "val", np.round(acc, 4), flush=True)

    print(pd.Series(check).round(4).to_string())


if __name__ == "__main__":
    main()
