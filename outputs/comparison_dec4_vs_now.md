# What changed: December 4 split vs. half of magentic-one in training

Dec 4: magentic-one and debate fully held out. Now: debate dropped; magentic-one split 50/50 by task (419 runs to train, 392 held out). Validation, test and Who&When contain the same runs in both. Held-out numbers for Dec 4 are re-scored on the same 392 runs, from the Dec 4 models' saved predictions.

## 1. Data and splits

| split              |   Dec 4 runs |   Now runs | Dec 4 frameworks                                       | Now frameworks                                                       |
|:-------------------|-------------:|-----------:|:-------------------------------------------------------|:---------------------------------------------------------------------|
| Train              |         3532 |       3951 | alfagent, dylan, macnet, mathchat, metagpt, smolagents | alfagent, dylan, macnet, magentic-one, mathchat, metagpt, smolagents |
| Validation         |          721 |        721 | alfagent, dylan, macnet, mathchat, metagpt, smolagents | alfagent, dylan, macnet, mathchat, metagpt, smolagents               |
| Test               |          746 |        746 | alfagent, dylan, macnet, mathchat, metagpt, smolagents | alfagent, dylan, macnet, mathchat, metagpt, smolagents               |
| Held-out           |         1052 |        392 | debate, magentic-one                                   | magentic-one                                                         |
| Who&When (natural) |          181 |        181 | 2 subsets                                              | 2 subsets                                                            |

## 2a. Main models, top-1 %: Validation (721 runs)

| model                    |   Dec 4 |   now | change [95% CI]   |
|:-------------------------|--------:|------:|:------------------|
| Random step              |    26.2 |  26.2 | 0.0 (unchanged)   |
| First step               |     6.5 |   6.5 | 0.0 (unchanged)   |
| Last step                |    46.3 |  46.3 | 0.0 (unchanged)   |
| First tool error         |    34.8 |  34.8 | 0.0 (unchanged)   |
| Positional prior         |    45.7 |  45.7 | 0.0 (unchanged)   |
| Logistic regression      |    52.7 |  51.6 | -1.1 [-2.4, +0.3] |
| LightGBM                 |    78.8 |  78.4 | -0.4 [-2.3, +1.5] |
| TF-IDF                   |    90.8 |  91   | +0.1 [-0.7, +1.1] |
| Per-step MLP             |    83.9 |  83.1 | -0.8 [-2.2, +0.6] |
| Hierarchical transformer |    75   |  77.2 | +2.2 [+0.5, +4.2] |

## 2b. Main models, top-1 %: Test (746 runs)

| model                    |   Dec 4 |   now | change [95% CI]   |
|:-------------------------|--------:|------:|:------------------|
| Random step              |    26.2 |  26.2 | 0.0 (unchanged)   |
| First step               |     5.5 |   5.5 | 0.0 (unchanged)   |
| Last step                |    48   |  48   | 0.0 (unchanged)   |
| First tool error         |    39.9 |  39.9 | 0.0 (unchanged)   |
| Positional prior         |    47.8 |  47.8 | 0.0 (unchanged)   |
| Logistic regression      |    54.6 |  53.9 | -0.7 [-2.0, +0.6] |
| LightGBM                 |    74.5 |  74.1 | -0.4 [-2.0, +1.3] |
| TF-IDF                   |    90.8 |  90.3 | -0.4 [-1.0, +0.1] |
| Per-step MLP             |    80.1 |  79.4 | -0.7 [-2.2, +0.8] |
| Hierarchical transformer |    72.1 |  73.1 | +1.1 [-0.4, +2.7] |

## 2c. Main models, top-1 %: Held-out (same 392 magentic-one runs) (392 runs)

| model                    |   Dec 4 |   now | change [95% CI]      |
|:-------------------------|--------:|------:|:---------------------|
| Random step              |    22.6 |  22.6 | 0.0 (unchanged)      |
| First step               |    11.7 |  11.7 | 0.0 (unchanged)      |
| Last step                |    60.7 |  60.7 | 0.0 (unchanged)      |
| First tool error         |    56.4 |  56.4 | 0.0 (unchanged)      |
| Positional prior         |    59.9 |  59.9 | 0.0 (unchanged)      |
| Logistic regression      |    49.2 |  55.4 | +6.1 [+3.9, +9.0]    |
| LightGBM                 |    43.1 |  71.7 | +28.6 [+22.7, +35.3] |
| TF-IDF                   |    48.2 |  79.8 | +31.6 [+26.6, +37.3] |
| Per-step MLP             |    31.1 |  64.6 | +33.5 [+28.5, +38.3] |
| Hierarchical transformer |    49.2 |  58.9 | +9.7 [+6.2, +13.0]   |

## 2d. Main models, top-1 %: Who&When (181 runs)

| model                    |   Dec 4 |   now | change [95% CI]   |
|:-------------------------|--------:|------:|:------------------|
| Random step              |     9.6 |   9.6 | 0.0 (unchanged)   |
| First step               |    11.6 |  11.6 | 0.0 (unchanged)   |
| Last step                |     3.9 |   3.9 | 0.0 (unchanged)   |
| First tool error         |    11.6 |  11.6 | 0.0 (unchanged)   |
| Positional prior         |     3   |   3   | 0.0 (unchanged)   |
| Logistic regression      |     5.5 |   5.5 | 0.0 (unchanged)   |
| LightGBM                 |     9.9 |   7.2 | -2.8 [-7.3, +1.7] |
| TF-IDF                   |     1.7 |   4.4 | +2.8 [+0.0, +5.7] |
| Per-step MLP             |    11   |   7.4 | -3.7 [-7.7, +0.4] |
| Hierarchical transformer |    10.1 |   5.7 | -4.4 [-7.9, -1.3] |

## 3. Neural models, top-1 % per seed (0 / 1 / 2)

| model                    | split                                 | Dec 4 seeds        | now seeds          |
|:-------------------------|:--------------------------------------|:-------------------|:-------------------|
| Per-step MLP             | Validation                            | 85.0 / 82.9 / 83.6 | 83.6 / 81.4 / 84.2 |
| Per-step MLP             | Test                                  | 79.4 / 80.2 / 80.7 | 79.0 / 79.2 / 80.0 |
| Per-step MLP             | Held-out (same 392 magentic-one runs) | 46.2 / 11.7 / 35.5 | 65.8 / 63.5 / 64.5 |
| Per-step MLP             | Who&When                              | 12.2 / 10.5 / 10.5 | 5.0 / 9.4 / 7.7    |
| Hierarchical transformer | Validation                            | 73.2 / 75.0 / 76.7 | 78.6 / 74.8 / 78.1 |
| Hierarchical transformer | Test                                  | 70.1 / 72.7 / 73.5 | 74.0 / 71.3 / 74.1 |
| Hierarchical transformer | Held-out (same 392 magentic-one runs) | 50.3 / 51.8 / 45.7 | 61.5 / 56.9 / 58.4 |
| Hierarchical transformer | Who&When                              | 5.5 / 8.8 / 16.0   | 7.7 / 5.0 / 4.4    |

## 4. Key paired differences, top-1 points [95% CI]

| split                                 | comparison             | Dec 4                | now                  |
|:--------------------------------------|:-----------------------|:---------------------|:---------------------|
| Validation                            | Transformer − MLP      | -8.9 [-11.4, -6.4]   | -5.9 [-8.1, -3.6]    |
| Validation                            | Transformer − LightGBM | -3.8 [-7.8, +0.6]    | -1.2 [-4.7, +2.4]    |
| Validation                            | TF-IDF − Transformer   | +15.9 [+11.6, +20.3] | +13.8 [+10.4, +17.1] |
| Test                                  | Transformer − MLP      | -8.0 [-11.1, -5.0]   | -6.3 [-8.7, -3.9]    |
| Test                                  | Transformer − LightGBM | -2.5 [-6.4, +1.4]    | -1.0 [-4.6, +2.7]    |
| Test                                  | TF-IDF − Transformer   | +18.7 [+15.3, +22.0] | +17.2 [+13.8, +20.0] |
| Held-out (same 392 magentic-one runs) | Transformer − MLP      | +18.1 [+14.1, +22.3] | -5.7 [-9.2, -2.5]    |
| Held-out (same 392 magentic-one runs) | Transformer − LightGBM | +6.1 [-0.0, +13.0]   | -12.8 [-16.7, -9.0]  |
| Held-out (same 392 magentic-one runs) | TF-IDF − Transformer   | -1.0 [-8.6, +5.7]    | +20.9 [+15.7, +26.3] |
| Who&When                              | Transformer − MLP      | -0.9 [-5.1, +3.4]    | -1.7 [-5.4, +1.7]    |
| Who&When                              | Transformer − LightGBM | +0.2 [-4.8, +5.5]    | -1.5 [-6.3, +3.0]    |
| Who&When                              | TF-IDF − Transformer   | -8.5 [-12.2, -5.0]   | -1.3 [-5.0, +2.4]    |

## 5a. Fair comparison: what context adds (full minus masked transformer), points [95% CI]

| split                                 | input                           | Dec 4 full−masked    | now full−masked   |
|:--------------------------------------|:--------------------------------|:---------------------|:------------------|
| Validation                            | Short text                      | -1.9 [-3.6, -0.2]    | -2.9 [-4.9, -0.6] |
| Validation                            | Long text                       | -0.5 [-2.2, +1.2]    | -0.9 [-2.7, +0.9] |
| Validation                            | Style-normalized                | +0.8 [-1.0, +2.8]    | -0.8 [-2.8, +1.2] |
| Validation                            | Long, no length/position        | +1.7 [+0.2, +3.2]    | -0.8 [-2.3, +0.8] |
| Validation                            | Style-norm., no length/position | +1.1 [-0.3, +2.6]    | +0.6 [-0.5, +1.8] |
| Test                                  | Short text                      | -3.8 [-6.1, -1.6]    | -2.9 [-4.9, -1.0] |
| Test                                  | Long text                       | +0.8 [-1.0, +2.4]    | -2.0 [-3.8, -0.1] |
| Test                                  | Style-normalized                | -0.6 [-2.4, +1.3]    | -1.2 [-2.9, +0.5] |
| Test                                  | Long, no length/position        | +2.2 [+0.7, +3.8]    | +0.1 [-1.6, +1.8] |
| Test                                  | Style-norm., no length/position | +0.6 [-0.8, +2.0]    | -1.5 [-2.8, -0.1] |
| Held-out (same 392 magentic-one runs) | Short text                      | -15.6 [-20.1, -11.1] | +3.7 [+0.9, +6.5] |
| Held-out (same 392 magentic-one runs) | Long text                       | -12.4 [-17.0, -8.4]  | +6.0 [+2.7, +9.2] |
| Held-out (same 392 magentic-one runs) | Style-normalized                | -4.7 [-8.7, -1.3]    | +2.3 [-0.9, +5.3] |
| Held-out (same 392 magentic-one runs) | Long, no length/position        | +10.4 [+7.2, +13.6]  | -3.5 [-6.2, -0.9] |
| Held-out (same 392 magentic-one runs) | Style-norm., no length/position | +5.4 [+1.5, +9.3]    | -1.1 [-2.8, +0.7] |
| Who&When                              | Short text                      | +3.5 [+0.9, +6.4]    | +1.8 [-1.3, +5.0] |
| Who&When                              | Long text                       | -0.7 [-3.6, +1.9]    | -0.4 [-3.4, +2.7] |
| Who&When                              | Style-normalized                | +0.4 [-2.1, +2.7]    | +2.0 [-0.6, +4.7] |
| Who&When                              | Long, no length/position        | -5.3 [-8.5, -2.3]    | +3.3 [+0.9, +6.0] |
| Who&When                              | Style-norm., no length/position | -2.8 [-5.6, +0.2]    | -0.4 [-2.0, +1.3] |

## 5b. Fair comparison: top-1 % of each network

| split                                 | input                           |   Dec 4 full |   now full |   Dec 4 masked |   now masked |   Dec 4 MLP |   now MLP |
|:--------------------------------------|:--------------------------------|-------------:|-----------:|---------------:|-------------:|------------:|----------:|
| Validation                            | Short text                      |         76.4 |       76   |           78.3 |         78.8 |        81.4 |      81.4 |
| Validation                            | Long text                       |         78.6 |       78.2 |           79.1 |         79.1 |        84   |      84.3 |
| Validation                            | Style-normalized                |         76.8 |       78.2 |           76   |         79   |        84.2 |      82.7 |
| Validation                            | Long, no length/position        |         82.2 |       81.6 |           80.4 |         82.4 |        82.8 |      83   |
| Validation                            | Style-norm., no length/position |         79.1 |       80.8 |           77.9 |         80.2 |        81.4 |      82.8 |
| Test                                  | Short text                      |         72.5 |       74.1 |           76.4 |         77   |        79.3 |      78.9 |
| Test                                  | Long text                       |         77.2 |       76.1 |           76.5 |         78.1 |        80.7 |      80.8 |
| Test                                  | Style-normalized                |         75.9 |       77.3 |           76.5 |         78.4 |        82.2 |      81.5 |
| Test                                  | Long, no length/position        |         78.2 |       78   |           76   |         77.8 |        77.4 |      77.6 |
| Test                                  | Style-norm., no length/position |         79.7 |       79.3 |           79   |         80.7 |        80.9 |      81   |
| Held-out (same 392 magentic-one runs) | Short text                      |         30.4 |       59.8 |           46   |         56   |        36.9 |      61.1 |
| Held-out (same 392 magentic-one runs) | Long text                       |         30.2 |       60.4 |           42.6 |         54.4 |        39.8 |      60.9 |
| Held-out (same 392 magentic-one runs) | Style-normalized                |         28.6 |       57.8 |           33.2 |         55.5 |        26   |      59.9 |
| Held-out (same 392 magentic-one runs) | Long, no length/position        |         50.9 |       59.7 |           40.5 |         63.2 |        49.7 |      62.9 |
| Held-out (same 392 magentic-one runs) | Style-norm., no length/position |         31.6 |       54.1 |           26.2 |         55.2 |        31.6 |      58.8 |
| Who&When                              | Short text                      |         11.8 |        9.9 |            8.3 |          8.1 |        12   |      10.1 |
| Who&When                              | Long text                       |          7.9 |        7.7 |            8.7 |          8.1 |         7.7 |       4.4 |
| Who&When                              | Style-normalized                |          8.1 |        7.4 |            7.7 |          5.3 |         9.2 |       6.6 |
| Who&When                              | Long, no length/position        |          5.3 |        7   |           10.6 |          3.6 |         7   |       5.8 |
| Who&When                              | Style-norm., no length/position |          7   |        7.9 |            9.8 |          8.3 |         5.3 |       6.8 |

## 5c. Fair comparison baselines, top-1 %

| split                                 |   Dec 4 LightGBM |   Dec 4 TF-IDF (long) |   now LightGBM |   now TF-IDF (long) |
|:--------------------------------------|-----------------:|----------------------:|---------------:|--------------------:|
| Validation                            |             75.9 |                  89.5 |           75   |                90.6 |
| Test                                  |             73.1 |                  91   |           71.7 |                90.3 |
| Held-out (same 392 magentic-one runs) |             39   |                  46.7 |           71.7 |                79.1 |
| Who&When                              |             11.6 |                   1.7 |            6.6 |                 4.4 |

## 6. Artifact probe AUROC (one step's words; 0.5 = guessing, 1 = perfect, plan limit 0.95)

| split                                 |   Dec 4 |   now |
|:--------------------------------------|--------:|------:|
| Validation                            |   0.984 | 0.984 |
| Test                                  |   0.981 | 0.98  |
| Held-out (same 392 magentic-one runs) |   0.688 | 0.915 |
| Who&When                              |   0.472 | 0.367 |

## 7. PSI against the training data (<0.10 stable, 0.10–0.25 moderate, >0.25 major). Held-out: Dec 4 = magentic-one+debate, now = magentic-one half

| variable                       |   val Dec 4 |   val now |   test Dec 4 |   test now |   heldout_fw Dec 4 |   heldout_fw now |   natural Dec 4 |   natural now |
|:-------------------------------|------------:|----------:|-------------:|-----------:|-------------------:|-----------------:|----------------:|--------------:|
| rel_pos                        |       0.004 |     0.004 |        0.001 |      0     |              0.155 |            0.074 |           0.171 |         0.138 |
| idx                            |       0.032 |     0.044 |        0.015 |      0.008 |              0.429 |            0.375 |           1.021 |         1.053 |
| log_T                          |       0.082 |     0.117 |        0.048 |      0.045 |              3.162 |            4.163 |           2.376 |         2.323 |
| is_first                       |       0.002 |     0.002 |        0.001 |      0.001 |              0     |            0     |           0.16  |         0.161 |
| is_last                        |       0.002 |     0.002 |        0.001 |      0.001 |              0     |            0     |           0.16  |         0.161 |
| log_chars                      |       0.065 |     0.079 |        0.031 |      0.051 |              1.427 |            1.341 |           1.291 |         1.132 |
| err_field                      |       0.001 |     0.001 |        0.002 |      0.003 |              0.071 |            0.062 |           0.071 |         0.062 |
| err_text                       |       0.006 |     0.003 |        0.001 |      0     |              0.024 |            0.03  |           0.006 |         0.01  |
| is_final                       |       0.002 |     0     |        0.005 |      0.011 |              0.728 |            0.64  |           0.728 |         0.64  |
| has_code                       |       0.031 |     0.007 |        0.037 |      0.08  |              3.787 |            3.318 |           3.787 |         3.318 |
| handoff                        |       0     |     0.028 |        0.011 |      0.077 |              2.063 |            1.592 |           0.554 |         0.329 |
| overlap                        |       0.01  |     0.014 |        0.012 |      0.016 |              0.206 |            0.105 |           0.392 |         0.392 |
| steps per run (T)              |       0.02  |     0.025 |        0.03  |      0.017 |              3.655 |            3.586 |           4.416 |         4.231 |
| decisive-step position (label) |       0.017 |     0.017 |        0.014 |      0.018 |              0.169 |            0.162 |           0.983 |         1.03  |
| score: logistic regression     |       0.018 |     0.039 |        0.031 |      0.021 |              0.664 |            0.857 |           1.823 |         1.06  |
| score: lightgbm_rank           |       0.035 |     0.048 |        0.021 |      0.012 |              0.847 |            1.028 |           0.121 |         0.837 |
| score: TF-IDF                  |       0.069 |     0.126 |        0.02  |      0.018 |              1.945 |            1.934 |           2.771 |         2.755 |