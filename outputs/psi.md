# Population stability index against the training data

PSI < 0.10 stable, 0.10-0.25 moderate, > 0.25 major shift. Bins: train deciles, or values if at most 10.

Populations: train 24,584 steps / 3,951 runs; val 5,028 steps / 721 runs; test 4,394 steps / 746 runs; heldout_fw 2,362 steps / 392 runs; natural 3,985 steps / 181 runs

| kind         | variable                       | val              | test           | heldout_fw       | natural          | all non-train    |
|:-------------|:-------------------------------|:-----------------|:---------------|:-----------------|:-----------------|:-----------------|
| step feature | rel_pos                        | 0.004 (stable)   | 0.000 (stable) | 0.074 (stable)   | 0.138 (moderate) | 0.013 (stable)   |
| step feature | idx                            | 0.044 (stable)   | 0.008 (stable) | 0.375 (major)    | 1.053 (major)    | 0.087 (stable)   |
| step feature | log_T                          | 0.117 (moderate) | 0.045 (stable) | 4.163 (major)    | 2.323 (major)    | 0.099 (stable)   |
| step feature | is_first                       | 0.002 (stable)   | 0.001 (stable) | 0.000 (stable)   | 0.161 (moderate) | 0.008 (stable)   |
| step feature | is_last                        | 0.002 (stable)   | 0.001 (stable) | 0.000 (stable)   | 0.161 (moderate) | 0.008 (stable)   |
| step feature | log_chars                      | 0.079 (stable)   | 0.051 (stable) | 1.341 (major)    | 1.132 (major)    | 0.082 (stable)   |
| step feature | err_field                      | 0.001 (stable)   | 0.003 (stable) | 0.062 (stable)   | 0.062 (stable)   | 0.001 (stable)   |
| step feature | err_text                       | 0.003 (stable)   | 0.000 (stable) | 0.030 (stable)   | 0.010 (stable)   | 0.000 (stable)   |
| step feature | is_final                       | 0.000 (stable)   | 0.011 (stable) | 0.640 (major)    | 0.640 (major)    | 0.012 (stable)   |
| step feature | has_code                       | 0.007 (stable)   | 0.080 (stable) | 3.318 (major)    | 3.318 (major)    | 0.075 (stable)   |
| step feature | handoff                        | 0.028 (stable)   | 0.077 (stable) | 1.592 (major)    | 0.329 (major)    | 0.053 (stable)   |
| step feature | overlap                        | 0.014 (stable)   | 0.016 (stable) | 0.105 (moderate) | 0.392 (major)    | 0.043 (stable)   |
| run          | steps per run (T)              | 0.025 (stable)   | 0.017 (stable) | 3.586 (major)    | 4.231 (major)    | 0.079 (stable)   |
| run          | decisive-step position (label) | 0.017 (stable)   | 0.018 (stable) | 0.162 (moderate) | 1.030 (major)    | 0.008 (stable)   |
| model score  | score: logistic regression     | 0.039 (stable)   | 0.021 (stable) | 0.857 (major)    | 1.060 (major)    | 0.069 (stable)   |
| model score  | score: lightgbm_rank           | 0.048 (stable)   | 0.012 (stable) | 1.028 (major)    | 0.837 (major)    | 0.040 (stable)   |
| model score  | score: TF-IDF                  | 0.126 (moderate) | 0.018 (stable) | 1.934 (major)    | 2.755 (major)    | 0.145 (moderate) |