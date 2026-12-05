"""Fair comparison, feature side: LightGBM on the fit part, early stopping on dev, with length and/or position
features removed. Scores the ablation on validation (outputs/experiments/lightgbm_ablation.csv) and saves the full model's
predictions for every split as `lightgbm_fit`. Separate from x01/x03 because LightGBM and PyTorch crash in one process on macOS."""
import lightgbm as lgb
import pandas as pd

from common import NAT_STEPS, OUT, eval_preds, fair_parts, grouped_bootstrap, load_runs_steps, run_scores, save_preds
from s03_baselines import build_features

X = OUT / "experiments"
X.mkdir(exist_ok=True)
runs, steps = load_runs_steps()
runs = runs[runs.split.isin(["train", "val"])].copy()
other = {s: steps[steps.split == s].sort_values(["run_id", "idx"]) for s in ("test", "heldout_fw")}   # predicted, never fitted
if NAT_STEPS.exists():
    other["natural"] = pd.read_pickle(NAT_STEPS).sort_values(["run_id", "idx"])
steps = steps[steps.run_id.isin(runs.index)].sort_values(["run_id", "idx"]).reset_index(drop=True)
runs["part"] = fair_parts(runs)
part = steps.run_id.map(runs.part)
F, D, V = [(part == x).to_numpy() for x in ("fit", "dev", "val")]
av, kv = steps[F].agent.value_counts().head(30).index, steps[F].kind.value_counts().head(10).index
Xall = build_features(steps, av, kv)
gs = lambda m: steps[m].groupby("run_id", sort=False).size().to_numpy()  # noqa: E731
pos = ["rel_pos", "idx", "log_T", "is_first", "is_last", "is_final"]
rows = []
Rv = runs[runs.part == "val"]
for nm, drop in {"all": [], "no_length": ["log_chars"], "no_position": pos, "no_length_position": ["log_chars"] + pos}.items():
    Xd = Xall.drop(columns=drop)
    m = lgb.LGBMRanker(n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    m.fit(Xd[F], steps.label[F], group=gs(F), eval_set=[(Xd[D], steps.label[D])], eval_group=[gs(D)], eval_at=[1],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    pv = run_scores(steps[V].assign(s=m.predict(Xd[V])), "s")
    t1 = eval_preds(pv, Rv).top1
    rows.append(dict(features=nm, val_top1=t1.mean(), lo=grouped_bootstrap(t1, Rv.loc[t1.index, "group"])[0],
                     hi=grouped_bootstrap(t1, Rv.loc[t1.index, "group"])[1], iterations=m.best_iteration_))
    if nm == "all":
        save_preds("lightgbm_fit", "val", pv)
        for sp, d in other.items():
            save_preds("lightgbm_fit", sp, run_scores(d.assign(s=m.predict(build_features(d, av, kv))), "s"))
res = pd.DataFrame(rows)
res.to_csv(X / "lightgbm_ablation.csv", index=False)
print(res.round(4).to_string(index=False))
