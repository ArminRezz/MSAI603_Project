# Data tables

Two stored tables. `runs.pkl` is one failed attempt. `steps.pkl` is one step of that attempt. `run_id` links them. Models read these tables. Column lists below are the Native columns. The pipeline and the libraries are in `DATA_FLOW.md`.

| Table | Who&When Pro | Who&When |
|---|---|---|
| Raw log, original columns | `data/whowhen_pro/downloaded_runs.pkl` | The two parquet files. They are not saved. |
| Native run | `data/whowhen_pro/runs.pkl` | `data/who_and_when/runs.pkl` |
| Native step | `data/whowhen_pro/steps.pkl` | `data/who_and_when/steps.pkl` |

Who&When Pro is the training data. A row's `split` is `train`, `validation`, `test`, or `heldout_framework`.

Who&When is the check after the models are fit. It uses the same step columns. It is a different dataset from the Pro rows whose `split` is `test`.

## Run row

One row per failed attempt. `run_id` is the index.

| Job | Column | What it holds |
|---|---|---|
| Identity | `run_id` | id of this attempt |
| Identity | `query` | the question |
| Identity | `T` | how many steps |
| Identity | `framework` | the agent system that wrote the log. `framework` and agent system are the same thing. Values look like `magentic-one`, `alfagent`, `dylan`. |
| Identity | `benchmark` | which benchmark the question came from |
| Identity | `group` | task group. Near-copy questions share a group and stay in one split |
| Answer | `label_idx` | the step number that is the answer. Target for the two neural nets |
| Answer | `gold_idx` | those step numbers again, as a list. Usually one number |
| Split | `split` | `train`, `validation`, `test`, or `heldout_framework`. `heldout_framework` is half of magentic-one, one agent system in this same Who&When Pro table. |
| Raw label, kept on the row | `gt_step` | the answer step as written in the Raw log |
| Raw label, kept on the row | `gt_agent` | the agent named in the raw label |
| Raw label, kept on the row | `mode` | the raw error-mode code |

## Step row

One row per step. `run_id` is a column.

| Job | Column | What it holds | Who reads it |
|---|---|---|---|
| Link | `run_id` | which attempt this step belongs to | every setup |
| Link | `idx` | step number inside that attempt, starting at 0 | rules, logistic regression, LightGBM. The neural nets use it as the position id |
| Link | `step_id` | the step's own coordinate in the Raw log | the data summary |
| Answer | `label` | 1 on the answer step, 0 on the others. Same fact as `label_idx` | logistic regression, LightGBM, TF-IDF |
| Text | `text` | the step text | TF-IDF |
| Text | `etext` | a shorter copy of the step text | the sentence vectors |
| Text | `agent` | who acted | logistic regression, LightGBM, the sentence vectors, the neural nets |
| Text | `kind` | what kind of step | logistic regression, LightGBM, the sentence vectors, the neural nets |
| Feature number | `T` | how many steps in the attempt | logistic regression, LightGBM, the neural nets, as `log_T` |
| Feature number | `rel_pos` | where this step sits, from 0 to 1 | rules, logistic regression, LightGBM, the neural nets |
| Feature number | `err_field` | the log already has an error field | rules, logistic regression, LightGBM, the neural nets |
| Feature number | `err_text` | the step text contains an error word | rules, logistic regression, LightGBM, the neural nets |
| Feature number | `is_final` | marked as a final answer | logistic regression, LightGBM, the neural nets |
| Feature number | `has_code` | the step has code | logistic regression, LightGBM, the neural nets |
| Feature number | `n_chars` | length of `text` | logistic regression, LightGBM, the neural nets, as `log_chars` |
| Feature number | `overlap` | word overlap with the question | logistic regression, LightGBM, the neural nets |
| Feature number | `handoff` | the agent changed from the previous step | logistic regression, LightGBM, the neural nets |
| Copied from the run | `split` | so a step can be filtered without joining | every fit script |
| Copied from the run | `framework` | copied from the matching run row | the report |
| Copied from the run | `group` | copied from the matching run row | the report |

The answer is stored twice. `label_idx` on the run is the step number. `label` on the steps is 1 on that step and 0 on the others.

## One Pro attempt

The run says the answer is step 1.

| run_id | query | T | label_idx | split |
|---|---|---|---|---|
| `run_17` | What is 2+2? | 2 | 1 | train |

The steps file has one row per step. Row `idx` 1 gets `label` 1.

| run_id | idx | text | label |
|---|---|---|---|
| `run_17` | 0 | I think it is 5 | 0 |
| `run_17` | 1 | the answer is 4 | 1 |

## Who&When

Same two tables, in `data/who_and_when/`. A person marked the step. Nothing is fit here. `split` is the string `who_and_when` on every row. `framework` is `ww_handcrafted` or `ww_algorithm`.

Two extra run columns: `agent_match` (the named agent is the agent on the marked step) and `task_in_train_or_validation` (this question, or a near-copy, is also in Pro train or validation).

`gt_step` keeps the number the person wrote. `label_idx` is that step's number after we build `steps.pkl`. Those two numbers match, except in the hand-crafted case below.

### Hand-crafted: the person's number counts a message we throw out

The raw log starts with the human question. That message is not a step, so it is removed before we number the steps. The person counted it.

| Raw index | Message | Kept? | Our `idx` |
|---|---|---|---|
| 0 | human: What is 2+2? | no | |
| 1 | orchestrator: I will search | yes | 0 |
| 2 | websurfer: the page says 5 | yes | 1 |

The person marked raw index 2, WebSurfer. After the human message is removed, that message is our step 1. So `gt_step` is 2 and `label_idx` is 1. `label` is 1 on the row with `idx` 1.

### Algorithm-generated: nothing is thrown out

The first message is already a step. The person marked step 0, so `gt_step` and `label_idx` are both 0. `label` is 1 on the row with `idx` 0.
