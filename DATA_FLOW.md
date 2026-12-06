# Data flow

Scripts share files, not objects. Paths live in `src/shared_paths.py`. Columns live in `DATA_TABLES.md`.

## Who&When Pro

```mermaid
flowchart LR
  raw["Raw log"] --> native["runs.pkl and steps.pkl"]
  native --> rules["Rules"]
  native --> facts["52 step numbers"]
  native --> words["step text"]
  facts --> logreg["Logistic regression"]
  facts --> lgb["LightGBM"]
  words --> tfidf["TF-IDF"]
  rules --> preds["03_fit/scores"]
  logreg --> preds
  lgb --> preds
  tfidf --> preds
  preds --> report["04_validation/results.md"]
```

`entire_pipeline.py` runs data in, then fit, then the validation report. The test is `python src/write_top1_report.py --split test`. Held-out magentic-one and Who&When are further tests on similar but slightly different data. They are not the test split.

The Raw log has eight agent systems. In the tables that column is called `framework`. The build keeps seven.

| `framework` (agent system) | What the build does with it |
|---|---|
| `debate` | Dropped. The label often names several agents, so there is no single step. Never becomes a row. |
| `magentic-one` | One value of `framework`, inside Who&When Pro. Cut in half by task. One half is `train`. The other half is marked `heldout_framework` and is never used to fit. That mark is not a separate dataset. |
| `alfagent`, `smolagents`, `mathchat`, `metagpt`, `macnet`, `dylan` | About 70% `train`, 15% `validation`, 15% `test`. |

| File | What it is |
|---|---|
| `data/whowhen_pro/downloaded_runs.pkl` | Raw log |
| `data/whowhen_pro/runs.pkl` | one attempt. Answer is `label_idx` |
| `data/whowhen_pro/steps.pkl` | one step. Answer is `label`. `run_id` links the two |
| `data/models/` | fitted weights |
| `outputs/03_fit/scores/<split>/<name>.pkl` | one score per step. The guess is the largest score in the run |

| Setup | Feature file | Input | Target |
|---|---|---|---|
| Rules | none. Uses `idx`, `rel_pos`, `err_field`, `err_text` | 4 fields | none |
| Logistic regression | `s02_step_facts.py` | 52 numbers | `label` |
| LightGBM | `s03_step_facts.py`, same 52 columns | 52 numbers | `label` |
| TF-IDF | `s04_step_words.py` | `text` | `label` |

Validation one-guess accuracy picks the setting. Rules have none. TF-IDF keeps `C` at 1.

| Step | Libraries |
|---|---|
| 1. Data in | huggingface_hub, pandas, matplotlib, tabulate |
| 2. Fit | scikit-learn, lightgbm, numpy, pandas |
| 3. Report | pandas, numpy, matplotlib, scipy, tabulate |

`pyarrow` is how pandas reads the Who&When parquet files, and how it stores the text columns inside the pickle tables. The full list is `requirements.txt`.

## Who&When

Run this after the Pro pipeline. It loads `data/models/` and scores those same models on a second dataset.

Pro plants the decisive step, and that is what the models were fit on. Who&When is real failed traces, and a person marked the decisive step. A planted step can look different from a real one, so Pro top-1 does not answer this. The Who&When table is whether the fitted models still find the step a person marked. Train, validation, and test stay on Pro.

```mermaid
flowchart LR
  raw["Two parquet files, not saved"] --> native["data/who_and_when/runs.pkl and steps.pkl"]
  weights["data/models/"] --> preds["03_fit/scores/who_and_when"]
  native --> preds
  preds --> report["further_who_and_when/results.md"]
```

| File | What it is |
|---|---|
| `Hand-Crafted.parquet`, `Algorithm-Generated.parquet` | Raw. Downloaded and not saved |
| `data/who_and_when/runs.pkl` | same run columns, plus `agent_match` and `task_in_train_or_validation`. Every `split` is `who_and_when` |
| `data/who_and_when/steps.pkl` | same step columns as Pro |
| `outputs/03_fit/scores/who_and_when/<name>.pkl` | scores from the Pro weights |

Hand-crafted logs drop the opening human message, so `label_idx` is `mistake_step - 1`. Algorithm-generated logs drop nothing, so `label_idx` equals `mistake_step`. The worked example is in `DATA_TABLES.md`.

After fit: `bash run_who_and_when.sh`. Held-out magentic-one: `bash run_heldout_framework.sh`.
