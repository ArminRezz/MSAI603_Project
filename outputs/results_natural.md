# Results on the `natural` split (181 runs, 138 task groups)

| model                     | family              | top-1 [95% CI]      |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:--------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 9.6% [9.0%, 10.4%]  |           |  0.289 |     0.269 | 0.271 |
| First step                | heuristic           | 11.6% [7.0%, 16.2%] |           |  0.376 |     0.304 | 0.324 |
| Last step                 | heuristic           | 3.9% [1.1%, 6.7%]   |           |  0.177 |     0.138 | 0.212 |
| First tool error          | heuristic           | 11.6% [7.7%, 16.2%] |           |  0.298 |     0.331 | 0.296 |
| Positional prior          | heuristic           | 3.0% [1.1%, 5.3%]   |           |  0.251 |     0.14  | 0.224 |
| Logistic regression       | per-step features   | 5.5% [2.3%, 9.2%]   |           |  0.138 |     0.221 | 0.212 |
| LightGBM LambdaRank       | per-step features   | 7.2% [3.8%, 11.1%]  |           |  0.365 |     0.232 | 0.293 |
| TF-IDF step text (LR)     | per-step text       | 4.4% [1.7%, 7.6%]   |           |  0.18  |     0.143 | 0.201 |
| Per-step MLP (no context) | per-step embeddings | 7.4% [4.2%, 10.6%]  |     0.022 |  0.274 |     0.219 | 0.252 |
| Hierarchical transformer  | whole-run context   | 5.7% [3.4%, 8.2%]   |     0.018 |  0.234 |     0.236 | 0.23  |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   |   mcnemar_p_s0 | only_first/second_right_s1   |   mcnemar_p_s1 | only_first/second_right_s2   |   mcnemar_p_s2 | only_first/second_right   |   mcnemar_p |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|---------------:|:-----------------------------|---------------:|:-----------------------------|---------------:|:--------------------------|------------:|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.0166 |      -0.0538 |       0.0167 | 12/7                         |         0.3593 | 6/14                         |         0.1153 | 5/11                         |         0.2101 |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |     -0.0147 |      -0.0634 |       0.0305 | 14/13                        |         1      | 8/12                         |         0.5034 | 8/13                         |         0.3833 |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.0166 |      -0.0345 |       0.069  |                              |                |                              |                |                              |                | 12/9                      |      0.6636 |
| Logistic regression vs TF-IDF step text (LR)          |      0.011  |      -0.0333 |       0.0529 |                              |                |                              |                |                              |                | 8/6                       |      0.7905 |
| Hierarchical transformer vs TF-IDF step text (LR)     |      0.0129 |      -0.0241 |       0.0503 | 14/8                         |         0.2863 | 8/7                          |         1      | 8/8                          |         1      |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |      0.0295 |      -0.0157 |       0.0762 | 9/8                          |         1      | 16/7                         |         0.0931 | 13/7                         |         0.2632 |                           |             |

## Top-1 by framework

| framework      |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:---------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| ww_algorithm   |    126 |         0.12  |              0.008 |                 0.063 |                 0.087 |                   0.04  |                       0.098 |                      0.077 |
| ww_handcrafted |     55 |         0.042 |              0.082 |                 0.036 |                 0.036 |                   0.055 |                       0.018 |                      0.012 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |      7 |              0.143 |                 0     |                 0     |                   0.143 |                       0     |                      0     |
| 6-10  |    123 |              0.016 |                 0.065 |                 0.098 |                   0.049 |                       0.1   |                      0.079 |
| 11-20 |     13 |              0.154 |                 0     |                 0     |                   0     |                       0     |                      0.051 |
| 21-40 |     12 |              0.042 |                 0     |                 0.083 |                   0.083 |                       0.056 |                      0     |
| 41+   |     26 |              0     |                 0.077 |                 0     |                   0     |                       0.013 |                      0     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     177 |             0.096 |             0.972 |
| Logistic regression       |     171 |             0.105 |             0.655 |
| LightGBM LambdaRank       |     168 |             0.101 |             0.613 |
| TF-IDF step text (LR)     |     173 |             0.052 |             0.746 |
| Per-step MLP (no context) |     172 |             0.087 |             0.593 |
| Hierarchical transformer  |     167 |             0.09  |             0.527 |

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]      |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:--------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 9.9% [7.6%, 12.4%]  |     0.039 |  0.285 |     0.258 | 0.274 |
| Masked transformer, short text                           | fair comparison | 8.1% [5.7%, 10.7%]  |     0.019 |  0.276 |     0.23  | 0.262 |
| MLP, short text                                          | fair comparison | 10.1% [6.4%, 14.1%] |     0.023 |  0.271 |     0.234 | 0.274 |
| Full transformer, long text                              | fair comparison | 7.7% [5.1%, 10.7%]  |     0     |  0.225 |     0.23  | 0.241 |
| Masked transformer, long text                            | fair comparison | 8.1% [5.6%, 11.1%]  |     0.014 |  0.273 |     0.254 | 0.255 |
| MLP, long text                                           | fair comparison | 4.4% [2.3%, 7.0%]   |     0.006 |  0.236 |     0.232 | 0.22  |
| Full transformer, style-normalized                       | fair comparison | 7.4% [5.0%, 10.0%]  |     0.037 |  0.252 |     0.267 | 0.247 |
| Masked transformer, style-normalized                     | fair comparison | 5.3% [3.2%, 7.7%]   |     0.008 |  0.223 |     0.228 | 0.225 |
| MLP, style-normalized                                    | fair comparison | 6.6% [4.4%, 9.2%]   |     0.017 |  0.225 |     0.243 | 0.237 |
| Full transformer, long text, no length/position          | fair comparison | 7.0% [3.8%, 10.4%]  |     0.008 |  0.229 |     0.242 | 0.239 |
| Masked transformer, long text, no length/position        | fair comparison | 3.6% [1.7%, 5.9%]   |     0.006 |  0.186 |     0.231 | 0.207 |
| MLP, long text, no length/position                       | fair comparison | 5.8% [3.4%, 8.9%]   |     0.008 |  0.181 |     0.232 | 0.22  |
| Full transformer, style-normalized, no length/position   | fair comparison | 7.9% [4.6%, 11.6%]  |     0.008 |  0.234 |     0.274 | 0.246 |
| Masked transformer, style-normalized, no length/position | fair comparison | 8.3% [5.2%, 11.8%]  |     0.011 |  0.236 |     0.289 | 0.252 |
| MLP, style-normalized, no length/position                | fair comparison | 6.8% [3.7%, 10.5%]  |     0.003 |  0.236 |     0.266 | 0.241 |
| TF-IDF, short text                                       | fair comparison | 4.4% [1.7%, 7.7%]   |           |  0.307 |     0.122 | 0.241 |
| TF-IDF, long text                                        | fair comparison | 4.4% [1.6%, 7.8%]   |           |  0.195 |     0.132 | 0.206 |
| TF-IDF, style-normalized                                 | fair comparison | 7.2% [3.9%, 11.1%]  |           |  0.202 |     0.268 | 0.219 |
| LightGBM (fair comparison)                               | fair comparison | 6.6% [3.2%, 10.2%]  |           |  0.32  |     0.254 | 0.274 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   |   mcnemar_p_s0 | only_first/second_right_s1   |   mcnemar_p_s1 | only_first/second_right_s2   |   mcnemar_p_s2 |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|---------------:|:-----------------------------|---------------:|:-----------------------------|---------------:|
| Full transformer, short text vs Masked transformer, short text                                                     |      0.0184 |      -0.013  |       0.05   | 17/14                        |         0.7201 | 9/9                          |         1      | 25/18                        |         0.3604 |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0018 |      -0.0441 |       0.0373 | 16/15                        |         1      | 11/23                        |         0.0576 | 20/10                        |         0.0987 |
| Full transformer, long text vs Masked transformer, long text                                                       |     -0.0037 |      -0.0345 |       0.0275 | 10/8                         |         0.8145 | 7/8                          |         1      | 11/14                        |         0.69   |
| Full transformer, long text vs MLP, long text                                                                      |      0.0331 |      -0      |       0.0667 | 13/6                         |         0.1671 | 12/6                         |         0.2379 | 12/7                         |         0.3593 |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |      0.0203 |      -0.0059 |       0.0473 | 16/8                         |         0.1516 | 12/7                         |         0.3593 | 5/7                          |         0.7744 |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |      0.0074 |      -0.0234 |       0.0387 | 15/8                         |         0.21   | 12/12                        |         1      | 5/8                          |         0.5811 |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |      0.0331 |       0.0093 |       0.0601 | 8/1                          |         0.0391 | 10/3                         |         0.0923 | 6/2                          |         0.2891 |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |      0.011  |      -0.0168 |       0.0355 | 5/3                          |         0.7266 | 12/7                         |         0.3593 | 3/4                          |         1      |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |     -0.0037 |      -0.0198 |       0.013  | 4/3                          |         1      | 4/3                          |         1      | 2/6                          |         0.2891 |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |      0.011  |      -0.0153 |       0.0403 | 9/5                          |         0.424  | 6/5                          |         1      | 5/4                          |         1      |
| Full transformer, short text vs TF-IDF, short text                                                                 |      0.0552 |       0.0144 |       0.0952 | 17/7                         |         0.0639 | 10/7                         |         0.6291 | 25/8                         |         0.0046 |
| MLP, short text vs TF-IDF, short text                                                                              |      0.0571 |       0.0057 |       0.1111 | 17/8                         |         0.1078 | 23/8                         |         0.0107 | 15/8                         |         0.21   |
| Full transformer, long text vs TF-IDF, long text                                                                   |      0.0331 |      -0.0036 |       0.0699 | 13/7                         |         0.2632 | 12/6                         |         0.2379 | 11/5                         |         0.2101 |
| MLP, long text vs TF-IDF, long text                                                                                |     -0      |      -0.0401 |       0.0422 | 7/8                          |         1      | 8/8                          |         1      | 9/8                          |         1      |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |      0.0018 |      -0.0348 |       0.0373 | 16/10                        |         0.3269 | 10/8                         |         0.8145 | 4/11                         |         0.1185 |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.0055 |      -0.0471 |       0.0337 | 8/9                          |         1      | 15/13                        |         0.8506 | 6/10                         |         0.4545 |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |      0.0331 |      -0.013  |       0.0776 | 17/11                        |         0.3449 | 11/12                        |         1      | 24/11                        |         0.041  |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |      0.011  |      -0.0351 |       0.0577 | 14/12                        |         0.845  | 13/11                        |         0.8388 | 13/11                        |         0.8388 |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |      0.0074 |      -0.0375 |       0.0485 | 16/9                         |         0.2295 | 14/11                        |         0.69   | 5/11                         |         0.2101 |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |      0.0032 |      -0.0435 |       0.0496 | 10/10                        |         1      | 12/10                        |         0.8318 | 9/10                         |         1      |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |      0.0129 |      -0.0323 |       0.0609 | 12/8                         |         0.5034 | 10/8                         |         0.8145 | 11/10                        |         1      |