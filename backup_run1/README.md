# Step-level failure attribution — code

Predict the decisive error step in failed multi-agent LLM runs (Who&When Pro, text split),
comparing per-step models with a hierarchical transformer that reads the whole run.

## Setup (MacBook, Apple silicon)

```bash
cd failure_attribution
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
brew install libomp        # needed by LightGBM on macOS (skip if you have no Homebrew; code falls back)
```

## Run

```bash
bash run_all.sh --smoke    # ~2 min on fake data: checks every script works on your machine
bash run_all.sh            # real data, roughly 20-40 min on an M4
```

Each step can also be run on its own (`python src/s0X_....py`); logs go to `outputs/log_*.txt`.

| Script | What it does | Output |
|---|---|---|
| `s01_download.py` | Downloads only the **text** split (6,257 runs) | `data/raw_text.pkl` |
| `s02_build.py` | Parses runs into steps; works out each framework's step numbering and validates every label; grouped 70/15/15 split by task; holds out 2 frameworks | `data/runs.pkl`, `data/steps.pkl`, `outputs/data_stats.md`, `outputs/example_run.md`, `fig1_data.png` |
| `s03_baselines.py` | Random / first / last / first-error / positional prior; logistic regression; LightGBM LambdaRank; TF-IDF injection-artifact probe | `outputs/preds/`, `outputs/baselines_log.json` |
| `s04_embed.py` | Frozen `all-MiniLM-L6-v2` vectors for every step and task (MPS GPU) | `data/embeddings.npz` |
| `s05_neural.py` | Hierarchical transformer vs per-step MLP on identical inputs (the context ablation), 3 seeds, early stopping on validation | `outputs/preds/`, `outputs/neural_log.json` |
| `s06_report.py` | Metrics, grouped bootstrap 95% CIs, McNemar + paired bootstrap tests, breakdowns, figures | `outputs/results_val.md`, `fig2`–`fig4` |

## Evaluation discipline

- All model selection uses **validation** only. `s06_report.py` reports validation by default.
- The test split and the two held-out frameworks are created and frozen in `s02`, and predictions are saved,
  but **do not run `s06_report.py --split test` / `--split heldout_fw` until the final report** (planned after Dec 3 freeze).
- Splits are grouped by task (hash of the task query), so injected variants of one seed run never cross splits;
  `s02` asserts there is no group overlap.
- Held-out frameworks default to the 3rd and 6th largest; override with `python src/s02_build.py --heldout fwA fwB`
  (then rerun s03–s06).

## Things to check after the real run

1. `outputs/log_02_build.txt` — the label-alignment table. `label_valid` should be ~1.0 for every framework.
   If a WARNING line appears, the step-numbering scheme for that framework is ambiguous: open two records
   in the Hugging Face viewer and confirm which step the label points to.
2. `outputs/baselines_log.json` → `artifact_probe`. AUROC above ~0.95 means injected steps give themselves
   away by wording (Section 8 risk) — report it as a finding.
3. `outputs/results_val.md` — the main table and paired comparisons.

## Not yet implemented (planned)

LLM-judge reference, auxiliary agent / error-mode heads, style normalization ("shift guard"),
Who&When natural-failure test, learning curve, component ablations, manual error analysis.
