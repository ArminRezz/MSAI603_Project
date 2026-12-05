# Jupyter notebooks

The same pipeline as `run_all.sh`, as notebooks. They call the functions in `src/`, so results match the scripts.

**Start:** from the project folder, `source .venv/bin/activate && jupyter lab`, then open this folder and choose the
kernel **MSAI603 (.venv)**.

| Notebook | What it does | Time on a Mac |
|---|---|---|
| `01_download_data` | download Who&When Pro (text split) | 1 min |
| `02_build_dataset` | step tables, labels, splits, statistics, independent check | 1 min |
| `03_baselines` | rules, logistic regression, LightGBM, TF-IDF probe | 1 min |
| `04_neural_models` | embeddings, MLP and transformer (3 seeds each) | 7 min |
| `05_who_and_when_build_and_features` | build the Who&When test set; feature-model predictions | 1 min |
| `06_who_and_when_neural` | Who&When embeddings; neural predictions | 1 min |
| `07_fair_comparison_lightgbm` | LightGBM without length/position | 1 min |
| `08_fair_comparison_neural` | tuning and final models of the fair comparison | 1.5 h |
| `09_results` | scores, PSI, review sheets | 1 min |

**Rules**
- Run them in order. Each notebook reads what the previous ones wrote to `data/` and `outputs/`.
- Use a **fresh kernel per notebook** (Kernel → Restart). LightGBM (03, 05, 07) and PyTorch (04, 06, 08) crash in one process on macOS.
- The notebooks write to the same `data/` and `outputs/` as the scripts, so running one replaces those results.
- Score test, held-out and Who&When only once, at the end (`09_results`).
