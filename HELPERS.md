# Helpers

The step scripts stay short. The longer work lives in `src/helpers/`. The prefix is the pipeline step, so the files sit together in the folder.

There is no step-2 helper. Step 2 is `src/s02_feature_creation/`.

## Step 1. Data in

Called from `src/s01_data_in/s03_build_steps.py`. The Who&When experiment also uses `step_rows_for` and `group_tasks`, so its rows have the same columns.

### `s01_data_in_native_step.py`

One Raw log entry becomes the text columns on a Native step row. `is_injected` is left out.

- `loadj` reads a cell that might already be parsed
- `step_agent`, `step_text` fill `agent` and `text`
- `err_field`, `err_text` are the two error flags
- `words` is the word set used for overlap with the question

### `s01_data_in_native_run.py`

Does not read the log. It names the task group and assigns `split`.

- `norm_hash` is the `group` id
- `split_of` is about 70% train, 15% validation, 15% test

### `s01_data_in_build_steps.py`

Raw Who&When Pro log to the two Native tables.

- `entries_of` unwraps the log into a list of steps
- `units_for` picks the step-number rule. One function per agent system: `alfagent_units`, `smolagents_units`, `magentic_units`, `mathchat_units`, `metagpt_units`, `macnet_units`, `debate_units`. Dylan uses the debate rule
- `gt_coord` reads the labeled step in that same numbering. `debate_label` and `macnet_label` are the two awkward cases
- `group_tasks` puts near-copy questions in one group, so they stay in one split. The pieces are `question_word_lists`, `phrases_in_each_question`, `distinctive_phrases`, `shared_phrase_counts`
- `one_step_row` and `step_rows_for` build the step rows. `label` is 1 on the decisive step
- `native_run_row` and `label_each_run` build the run rows. `label_idx` is that step's number
- `choose_split` and `assign_splits` write `train`, `validation`, `test`, or `heldout_framework`. The last of those is half of magentic-one
- `save_model_tables` writes `runs.pkl` and `steps.pkl`

### `s01_data_in_display.py`

Written at the end of step 1. It does not change the pickle files.

- `report_label_alignment` writes `outputs/01_data_in/label_alignment.csv`
- `write_dataset_stats` writes `outputs/01_data_in/dataset_stats.md`
- `write_length_figure` writes `outputs/01_data_in/run_lengths.png`
- `write_example_run` writes `outputs/01_data_in/example_run.md`

## Step 3. Fit

Called from the six scripts in `src/s03_models/`. The experiment calls the same scoring and encoding functions when it applies the saved weights.

### `s03_models_tables.py`

- `load_runs_steps` reads Who&When Pro `runs.pkl` and `steps.pkl`
- `load_tables` splits those into train, validation, test, and the magentic-one half
- `run_scores` turns step scores into one array per run
- `save_preds` writes `outputs/03_fit/scores/<split>/<name>.pkl`
- `save_fitted` adds the fitted weights to `data/models/feature_models.pkl`

### `s03_models_encode.py`

Used by step 2 as well, when the sentence vectors are built.

- `pick_device` chooses the machine the encoder or the neural nets run on
- `embed_text` is the string for one step: `agent | kind | etext`

### `s03_models_scoring.py`

- `gold_steps` is the step index that counts as correct, usually `label_idx`
- `rank_stats` is top-1, top-3, within one step, and reciprocal rank for one run. Ties are broken at random, and the expected value is returned
- `eval_preds` does that for every run

### `s03_models_neural.py`

The training loop for `s05_per_step_mlp.py` and `s06_hierarchical_transformer.py`. The target is `label_idx`.

- `prepare` lines the sentence vectors up with `steps.pkl`
- `vocab` is the agent names and step kinds counted on train
- `make_items` is one dict per run: the 782 numbers
- `collate` pads a batch out to the longest run
- `Attributor` is the network. `context` false is the per-step MLP. `context` true is the hierarchical transformer
- `train_epoch` is one pass over the training runs
- `train_one` fits one seed and stops when validation top-1 stops improving
- `save_checkpoint` writes `data/models/<name>_s<seed>.pt`
- `save_scores_for_each_split` writes the score files for validation, test, and the magentic-one half
- `predict` and `load_model` are what the Who&When score step calls. Nothing is fit there

## Step 4 and step 5. The report

Called from `src/write_top1_report.py`. The same code writes the validation table, the test table, the magentic-one half, and the Who&When table.

### `s04_display_bootstrap.py`

- `grouped_bootstrap` is the 95% interval. Whole task groups are resampled, so near-copy questions stay together

### `s04_display_report.py`

- `load_predictions` reads `outputs/03_fit/scores/<split>/<model>.pkl`
- `score_models` is the top-1 table. `one_model_row` is one line of it. `average_seed_frames` averages the seeds
- `paired_comparisons` is two models on the same runs. `run_was_correct` is whether that seed's guess was right
- `top1_by_framework`, `top1_by_length`, and `where_wrong_guesses_land` are the three breakdowns. `breakdowns` calls all three
- `save_accuracy_figure` writes `accuracy.png` in the report folder. `save_length_figure` writes `by_length.png` there. `save_training_figure` writes `outputs/03_fit/training_curves.png`
- `write_report` writes `results.md` in the report folder for that split
