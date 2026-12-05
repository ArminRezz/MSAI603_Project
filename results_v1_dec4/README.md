# Step-level failure attribution — code

Predict the decisive error step in failed multi-agent LLM runs (Who&When Pro, text split),
comparing per-step models with a hierarchical transformer that reads the whole run.

## Setup (MacBook, Apple silicon)

```bash
cd MSAI603_Project
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt        # or requirements-lock.txt for the exact versions used
brew install libomp        # needed by LightGBM on macOS (skip if you have no Homebrew; code falls back)
```

## Run

```bash
bash run_all.sh --smoke    # ~2 min on fake data in a temporary copy; does not touch data/ or outputs/
bash run_all.sh            # real data, roughly 5-15 min on an Apple-silicon Mac
```

Each step can also be run on its own (`python src/s0X_....py`); logs go to `outputs/log_*.txt`.

| Script | What it does | Output |
|---|---|---|
| `s01_download.py` | Downloads only the **text** split (6,257 runs) | `data/raw_text.pkl` |
| `s02_build.py` | Parses runs into steps; applies an explicit step-numbering rule per framework; grouped 70/15/15 split by task; holds out 2 frameworks | `data/runs.pkl`, `data/steps.pkl`, `outputs/data_stats.md`, `outputs/example_run.md`, `fig1_data.png` |
| `check_build.py` | Re-derives every label from the raw file without the builder's code; checks leakage keys, splits and metric code; stops the run on any mismatch | `outputs/log_02b_check.txt` |
| `s03_baselines.py` | Random / first / last / first-error / positional prior; logistic regression; LightGBM LambdaRank; TF-IDF injection-artifact probe | `outputs/preds/`, `outputs/baselines_log.json` |
| `s04_embed.py` | Frozen `all-MiniLM-L6-v2` vectors for every step and task (MPS GPU) | `data/embeddings.npz` |
| `s05_neural.py` | Hierarchical transformer vs per-step MLP on identical inputs (the context ablation), 3 seeds, early stopping on validation | `outputs/preds/`, `outputs/neural_log.json` |
| `s07_natural.py` | Who&When natural failures (external test): `--stage build`, `embed`, `features`, `neural`. Never trained on; saves predictions only | `data/natural_*.pkl`, `outputs/preds/*__natural.pkl` |
| `x00`, `x01`, `x03` | Fair comparison. `x00` LightGBM and its length/position ablation; `x01` shared code and the tuning grid; `x03` final models, TF-IDF AUROC and predictions for val, test, held-out and Who&When | `outputs/experiments/`, `outputs/preds/` |
| `s06_report.py` | Metrics, grouped bootstrap 95% CIs, McNemar (every seed) + paired bootstrap tests, fair-comparison table, breakdowns, figures | `outputs/results_val.md`, `fig2`–`fig4` |

## Evaluation discipline

- All model selection uses **validation** only. `s06_report.py` reports validation by default.
- The test split and the two held-out frameworks are created and frozen in `s02`, and predictions are saved,
  but **do not run `s06_report.py --split test` / `--split heldout_fw` / `--split natural` until the final report** (planned after Dec 3 freeze).
- Splits are grouped by task (exact and near-duplicate queries), so injected variants of one seed run never cross splits;
  `s02` asserts there is no group overlap.
- `run_all.sh` fixes the held-out frameworks: `--heldout magentic-one debate`.
- `check_build.py` also lists how often each kind and agent value is the labelled step (`outputs/leak_check_values.csv`).

## Things to check after the real run

1. `outputs/log_02_build.txt` — the label-alignment table. `label_valid` should be 1.0 for every framework,
   and `outputs/log_02b_check.txt` should end with `ALL CHECKS PASSED`.
2. `outputs/baselines_log.json` → `artifact_probe`. AUROC above ~0.95 means injected steps give themselves
   away by wording (Section 8 risk) — report it as a finding.
3. `outputs/results_val.md` — the main table and paired comparisons.

## Data decisions

- Runs whose label names several agents at once (204 debate, 2 dylan) are dropped: there is no single decisive step.
- 109 macnet runs list two accepted steps; either one counts as correct. Training uses the primary step.
- Model text comes from an allow-list of keys. `is_injected`, `is_replayed`, `is_live`, `injection_via` and `phase`
  reveal the label; magentic-one `ledger` is left out because it separates injected from other final steps.
- Splits group exact duplicates and near-duplicate task prompts (same task, different wrapper).
- `s03` computes probe AUROC on validation only; add `--probe-splits val test heldout_fw` for the final report.
- `backup_run1/` holds the first run (misaligned labels): do not report those numbers.

## Not yet implemented (planned)

LLM-judge reference, auxiliary agent / error-mode heads, style normalization ("shift guard"),
learning curve, component ablations, manual error analysis.
