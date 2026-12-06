# Decisive error step

An agent tries a task, writes a log, and fails. One step in that log is why. Each model scores every step. The guess is the step with the largest score. Top-1 is whether that guess is the labeled step. One run, one guess.

Column shapes are in `DATA_TABLES.md`. The file path for each step is in `DATA_FLOW.md`.

## Setup

From this folder, with Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

## Main run

Who&When Pro only. The decisive step was planted in the log. [Hugging Face: Leoxx/whowhen_pro](https://huggingface.co/datasets/Leoxx/whowhen_pro), file `data/text.jsonl`.

```bash
bash run_all.sh
```

That downloads the log, builds `data/whowhen_pro/runs.pkl` and `steps.pkl`, fits every model, and writes `outputs/04_validation/results.md`. The log of the run is `outputs/logs/pipeline.txt`. The neural nets are the slow part. This run does not score the Who&When dataset.

`src/entire_pipeline.py` is steps 1–4. Step 5, the test, is a later command.

1. **Data in.** The Raw log has eight agent systems. That column is called `framework`. `debate` is dropped. `magentic-one` is split in half. The other six go to train, validation, and test. The list is in `DATA_FLOW.md`.
2. **Features.** `data/whowhen_pro/sentence_vectors.npz`, for the two neural nets. The other models build their inputs inside their own scripts.
3. **Fit.** Train fits the weights. Validation one-guess accuracy picks the setting. Score files for the test rows are saved here. The test labels are not used.
4. **Validation report.** `outputs/04_validation/results.md` only. That table is for choosing a setting.

To run one script, use the same order. The last command is step 4. Skip a script when its output file is already there.

```bash
python src/s01_data_in/s02_download_whowhen_pro.py
python src/s01_data_in/s03_build_steps.py --heldout --drop debate --half-heldout magentic-one
python src/s02_feature_creation/s05_sentence_vectors.py
python src/s03_models/s01_rules.py
python src/s03_models/s02_logistic_regression.py
python src/s03_models/s03_lightgbm_rank.py
python src/s03_models/s04_tfidf.py
python src/s03_models/s05_per_step_mlp.py
python src/s03_models/s06_hierarchical_transformer.py
python src/write_top1_report.py
```

## Step 5. Test

This is the main testing phase. Same Who&When Pro logs as steps 1–4. The rows are the ones whose `split` is `test`. They were not used to fit the weights or to pick the setting. The score files were already written in step 3. This command writes the table.

```bash
python src/write_top1_report.py --split test
```

The table is `outputs/05_test/results.md`. This is the Pro number to quote.

## Further tests

Same weights from step 3. These are tests on similar but slightly different data. They are not step 5.

`heldout_framework` is not another dataset. It is half of **magentic-one**. Magentic-one is one value of `framework`, the column for the agent system, inside Who&When Pro. Step 1 cuts that system's tasks in half. One half is used to fit. The other half is marked `heldout_framework` and is never used to fit. `bash run_heldout_framework.sh` writes the table for that half.

| Test | How the data differs | Command | Table |
|---|---|---|---|
| Half of magentic-one | Same Who&When Pro logs. Only the magentic-one tasks that were never used to fit. The `split` value on those rows is `heldout_framework`. | `bash run_heldout_framework.sh` | `outputs/further_heldout_framework/results.md` |
| Who&When | A second dataset. A person marked the decisive step in a real failed trace. The Pro logs planted that step. | `bash run_who_and_when.sh` | `outputs/further_who_and_when/results.md` |

Run both after step 3. `src/entire_pipeline.py` does not call them.

`run_heldout_framework.sh` only writes the table. Step 3 already saved those scores.

`run_who_and_when.sh` does data in, features, and score for that dataset, then writes the table. It loads the weights from step 3.

## Read a result

Each table is the report for one pipeline step. The sections inside the file are the same.

| Table | Pipeline step |
|---|---|
| `outputs/04_validation/results.md` | Step 4. Validation report. For choosing a setting. |
| `outputs/05_test/results.md` | Step 5. Test. The main testing phase. |
| `outputs/further_heldout_framework/results.md` | Further test. Half of magentic-one, from Who&When Pro. |
| `outputs/further_who_and_when/results.md` | Further test. Who&When. |

Each `results.md` has the same sections:

- **Top-1 table.** One row per model. Top-1 is the fraction of runs whose guessed step is the labeled step. The bracket is a 95% interval from resampling whole task groups. `seed sd` is the spread across seeds. `top3` is whether the labeled step is among the three highest scores. `within1` is whether the guess is the labeled step or a neighbor. `mrr` is the mean reciprocal rank of the labeled step.
- **Paired comparisons.** Same runs, two models. The difference is model A’s top-1 minus model B’s. McNemar counts runs only one of the two got right.
- **By framework.** Top-1 for each value of `framework`, the agent system that wrote the log.
- **By run length.** Top-1 for short runs and long runs.
- **Where wrong guesses land.** Of the misses, how often the guess is the step after the label, and how often it is any later step.

Figures sit in the folder of the step that made them:

| Figure | Pipeline step | What it shows |
|---|---|---|
| `outputs/01_data_in/run_lengths.png` | Step 1. Data in | How long the runs are, and where the labeled step sits. |
| `outputs/<report>/accuracy.png` | The report you just wrote | Top-1 bar for each model, with the interval. |
| `outputs/<report>/by_length.png` | The report you just wrote | Top-1 against run length. |
| `outputs/03_fit/training_curves.png` | Step 3. Fit | Validation top-1 by epoch for the two neural nets, three seeds each. |

`<report>` is `04_validation`, `05_test`, `further_heldout_framework`, or `further_who_and_when`.

`outputs/01_data_in/dataset_stats.md` is the step 1 summary: how many runs, the split sizes, and label alignment per agent system.

## Models

All six read `data/whowhen_pro/runs.pkl` and `steps.pkl`. `label` is 1 on the decisive step. `label_idx` is that step’s number. They are the same answer.

| Model | Script | Input for one step | Count | Sees other steps | Trains on |
|---|---|---|---|---|---|
| Rules | `s01_rules.py` | step number, position, error flag, error words | 4 | no | nothing |
| Logistic regression | `s02_logistic_regression.py` | 12 step fields, 30 agent yes/no, 10 kind yes/no | 52 | no | `label` |
| LightGBM | `s03_lightgbm_rank.py` | the same 52 | 52 | no | `label` |
| TF-IDF | `s04_tfidf.py` | words and word pairs of the step text | up to 100,000 | no | `label` |
| Per-step MLP | `s05_per_step_mlp.py` | step summary, question summary, 11 step fields, agent, kind, position | 782 | no | `label_idx` |
| Hierarchical transformer | `s06_hierarchical_transformer.py` | the same 782 | 782 | yes | `label_idx` |

Rules write five scores from those 4 fields: random, first step, last step, first error, position prior. The 12 fields and the 782 breakdown are in `DATA_FLOW.md`.

## Files

Docs and entry points:

- `README.md` — this guide
- `DATA_FLOW.md` — Raw log to score file, the eight agent systems, libraries
- `DATA_TABLES.md` — columns, and the `label` / `label_idx` examples
- `HELPERS.md` — what each helper does, which pipeline step calls it, and its functions
- `requirements.txt` — libraries
- `run_all.sh` — steps 1–4
- `run_heldout_framework.sh` — further test. Half of magentic-one, from Who&When Pro. After step 3
- `run_who_and_when.sh` — further test, Who&When. After step 3
- `src/entire_pipeline.py` — the main run, in order
- `src/shared_paths.py` — file paths
- `src/write_top1_report.py` — saved scores to `outputs/<stage>/results.md`

Steps 1–4:

- `src/s01_data_in/s01_raw_record.py` — columns of one Raw Pro row
- `src/s01_data_in/s02_download_whowhen_pro.py` — download the Raw log
- `src/s01_data_in/s03_build_steps.py` — Raw log to `runs.pkl` and `steps.pkl`
- `src/s02_feature_creation/s02_step_facts.py` — 52 numbers for logistic regression
- `src/s02_feature_creation/s03_step_facts.py` — the same 52, for LightGBM
- `src/s02_feature_creation/s04_step_words.py` — step text for TF-IDF
- `src/s02_feature_creation/s05_sentence_vectors.py` — sentence vectors for the two neural nets
- `src/s03_models/s01_rules.py` through `s06_hierarchical_transformer.py` — one file per model

Further test, Who&When:

- `src/experiment_who_and_when/run.py` — `--stage data`, `features`, or `score`
- `src/experiment_who_and_when/load_and_score.py` — parquet to Native rows, then the saved weights

Helpers, called by the scripts above:

- `src/helpers/s01_data_in_native_step.py` — one Raw log entry to step columns
- `src/helpers/s01_data_in_native_run.py` — task group and `split`
- `src/helpers/s01_data_in_build_steps.py` — build the two Native tables
- `src/helpers/s01_data_in_display.py` — `dataset_stats.md`, `run_lengths.png`, `example_run.md`
- `src/helpers/s03_models_encode.py` — the string that becomes a sentence vector
- `src/helpers/s03_models_tables.py` — load Native rows, save scores and weights
- `src/helpers/s03_models_scoring.py` — one guess per run, top-1
- `src/helpers/s03_models_neural.py` — training loop for the two neural nets
- `src/helpers/s04_display_bootstrap.py` — the 95% interval
- `src/helpers/s04_display_report.py` — the results markdown, the accuracy figure, and the length figure

Written while running:

- `data/whowhen_pro/` — Pro Raw log, Native tables, sentence vectors
- `data/who_and_when/` — Who&When Native tables and sentence vectors
- `data/models/` — fitted weights
- `outputs/01_data_in/` — step 1. Counts, label alignment, one example run, run lengths
- `outputs/03_fit/scores/<split>/` — one score file per model. The folder is the split
- `outputs/03_fit/` — coefficients, feature importance, training logs, training curves
- `outputs/04_validation/` — step 4 table. `results.md`, `results.csv`, `accuracy.png`, `by_length.png`
- `outputs/05_test/` — step 5 table. Same four files
- `outputs/further_heldout_framework/` — half of magentic-one. Same four files
- `outputs/further_who_and_when/` — Who&When table. Same four files
- `outputs/logs/` — `pipeline.txt` from `run_all.sh`, and `results_log.csv` each time a table is written

Step 2 does not write into `outputs/`. Sentence vectors go to `data/`.
