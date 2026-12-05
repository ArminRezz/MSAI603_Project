# Population stability index against the training data

PSI < 0.10 stable, 0.10-0.25 moderate, > 0.25 major shift. Bins: train deciles, or values if at most 10.

Populations: train 21,999 steps / 3,532 runs; val 5,028 steps / 721 runs; test 4,394 steps / 746 runs; heldout_fw 6,393 steps / 1,052 runs; natural 3,985 steps / 181 runs

| kind         | variable                       | val            | test           | heldout_fw       | natural          | all non-train    |
|:-------------|:-------------------------------|:---------------|:---------------|:-----------------|:-----------------|:-----------------|
| step feature | rel_pos                        | 0.004 (stable) | 0.001 (stable) | 0.155 (moderate) | 0.171 (moderate) | 0.039 (stable)   |
| step feature | idx                            | 0.032 (stable) | 0.015 (stable) | 0.429 (major)    | 1.021 (major)    | 0.041 (stable)   |
| step feature | log_T                          | 0.082 (stable) | 0.048 (stable) | 3.162 (major)    | 2.376 (major)    | 0.189 (moderate) |
| step feature | is_first                       | 0.002 (stable) | 0.001 (stable) | 0.000 (stable)   | 0.160 (moderate) | 0.005 (stable)   |
| step feature | is_last                        | 0.002 (stable) | 0.001 (stable) | 0.000 (stable)   | 0.160 (moderate) | 0.005 (stable)   |
| step feature | log_chars                      | 0.065 (stable) | 0.031 (stable) | 1.427 (major)    | 1.291 (major)    | 0.236 (moderate) |
| step feature | err_field                      | 0.001 (stable) | 0.002 (stable) | 0.071 (stable)   | 0.071 (stable)   | 0.005 (stable)   |
| step feature | err_text                       | 0.006 (stable) | 0.001 (stable) | 0.024 (stable)   | 0.006 (stable)   | 0.003 (stable)   |
| step feature | is_final                       | 0.002 (stable) | 0.005 (stable) | 0.728 (major)    | 0.728 (major)    | 0.041 (stable)   |
| step feature | has_code                       | 0.031 (stable) | 0.037 (stable) | 3.787 (major)    | 3.787 (major)    | 0.240 (moderate) |
| step feature | handoff                        | 0.000 (stable) | 0.011 (stable) | 2.063 (major)    | 0.554 (major)    | 0.362 (major)    |
| step feature | overlap                        | 0.010 (stable) | 0.012 (stable) | 0.206 (moderate) | 0.392 (major)    | 0.049 (stable)   |
| run          | steps per run (T)              | 0.020 (stable) | 0.030 (stable) | 3.655 (major)    | 4.416 (major)    | 0.262 (major)    |
| run          | decisive-step position (label) | 0.017 (stable) | 0.014 (stable) | 0.169 (moderate) | 0.983 (major)    | 0.045 (stable)   |
| model score  | score: logistic regression     | 0.018 (stable) | 0.031 (stable) | 0.664 (major)    | 1.823 (major)    | 0.167 (moderate) |
| model score  | score: lightgbm_rank           | 0.035 (stable) | 0.021 (stable) | 0.847 (major)    | 0.121 (moderate) | 0.072 (stable)   |
| model score  | score: TF-IDF                  | 0.069 (stable) | 0.020 (stable) | 1.945 (major)    | 2.771 (major)    | 0.381 (major)    |