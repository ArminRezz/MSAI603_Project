# Results on the `natural` split (181 runs, 138 task groups)

| model                     | family              | top-1 [95% CI]      |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:--------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 9.6% [9.0%, 10.4%]  |           |  0.289 |     0.269 | 0.271 |
| First step                | heuristic           | 11.6% [7.0%, 16.2%] |           |  0.376 |     0.304 | 0.324 |
| Last step                 | heuristic           | 3.9% [1.1%, 6.7%]   |           |  0.177 |     0.138 | 0.212 |
| First tool error          | heuristic           | 11.6% [7.7%, 16.2%] |           |  0.298 |     0.331 | 0.296 |
| Positional prior          | heuristic           | 3.0% [1.1%, 5.3%]   |           |  0.251 |     0.14  | 0.224 |
| Logistic regression       | per-step features   | 5.5% [2.3%, 9.2%]   |           |  0.155 |     0.21  | 0.21  |
| LightGBM LambdaRank       | per-step features   | 9.9% [6.0%, 14.2%]  |           |  0.348 |     0.282 | 0.291 |
| TF-IDF step text (LR)     | per-step text       | 1.7% [0.0%, 3.8%]   |           |  0.171 |     0.119 | 0.195 |
| Per-step MLP (no context) | per-step embeddings | 11.0% [7.8%, 14.5%] |     0.01  |  0.37  |     0.285 | 0.305 |
| Hierarchical transformer  | whole-run context   | 10.1% [7.3%, 13.4%] |     0.054 |  0.319 |     0.249 | 0.285 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   |   mcnemar_p_s1 | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   |   mcnemar_p |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|---------------:|:-----------------------------|:---------------|:--------------------------|------------:|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.0092 |      -0.051  |       0.0335 | 7/19                         | 0.0290         | 14/17                        |         0.7201 | 23/13                        | 0.1325         |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |      0.0018 |      -0.0482 |       0.0546 | 9/17                         | 0.1686         | 14/16                        |         0.8555 | 27/16                        | 0.1263         |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.0442 |      -0.0108 |       0.0945 |                              |                |                              |                |                              |                | 16/8                      |      0.1516 |
| Logistic regression vs TF-IDF step text (LR)          |      0.0387 |       0.0058 |       0.0726 |                              |                |                              |                |                              |                | 9/2                       |      0.0654 |
| Hierarchical transformer vs TF-IDF step text (LR)     |      0.0847 |       0.0502 |       0.122  | 10/3                         | 0.0923         | 16/3                         |         0.0044 | 29/3                         | <0.0001        |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |      0.0939 |       0.06   |       0.1312 | 21/2                         | <0.0001        | 18/2                         |         0.0004 | 19/3                         | 0.0009         |                           |             |

## Top-1 by framework

| framework      |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:---------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| ww_algorithm   |    126 |         0.12  |              0.008 |                 0.063 |                 0.127 |                   0.008 |                       0.146 |                      0.13  |
| ww_handcrafted |     55 |         0.042 |              0.082 |                 0.036 |                 0.036 |                   0.036 |                       0.03  |                      0.036 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |      7 |              0.143 |                 0     |                 0.429 |                   0.143 |                       0.238 |                      0.048 |
| 6-10  |    123 |              0.016 |                 0.065 |                 0.114 |                   0.008 |                       0.138 |                      0.133 |
| 11-20 |     13 |              0.154 |                 0     |                 0     |                   0.077 |                       0     |                      0.051 |
| 21-40 |     12 |              0.042 |                 0     |                 0.083 |                   0     |                       0.056 |                      0     |
| 41+   |     26 |              0     |                 0.077 |                 0     |                   0     |                       0.026 |                      0.038 |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     177 |             0.096 |             0.972 |
| Logistic regression       |     171 |             0.105 |             0.655 |
| LightGBM LambdaRank       |     163 |             0.117 |             0.62  |
| TF-IDF step text (LR)     |     178 |             0.073 |             0.787 |
| Per-step MLP (no context) |     159 |             0.038 |             0.17  |
| Hierarchical transformer  |     171 |             0.047 |             0.363 |

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]      |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:--------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 11.8% [8.9%, 15.1%] |     0.026 |  0.365 |     0.267 | 0.303 |
| Masked transformer, short text                           | fair comparison | 8.3% [5.5%, 11.2%]  |     0.029 |  0.267 |     0.227 | 0.261 |
| MLP, short text                                          | fair comparison | 12.0% [8.8%, 15.5%] |     0.013 |  0.374 |     0.269 | 0.315 |
| Full transformer, long text                              | fair comparison | 7.9% [5.4%, 10.9%]  |     0.022 |  0.274 |     0.212 | 0.262 |
| Masked transformer, long text                            | fair comparison | 8.7% [5.7%, 11.9%]  |     0.034 |  0.265 |     0.258 | 0.262 |
| MLP, long text                                           | fair comparison | 7.7% [4.8%, 10.9%]  |     0.02  |  0.328 |     0.23  | 0.276 |
| Full transformer, style-normalized                       | fair comparison | 8.1% [5.4%, 10.9%]  |     0.025 |  0.282 |     0.26  | 0.256 |
| Masked transformer, style-normalized                     | fair comparison | 7.7% [5.4%, 10.2%]  |     0.019 |  0.258 |     0.245 | 0.249 |
| MLP, style-normalized                                    | fair comparison | 9.2% [6.2%, 12.7%]  |     0.019 |  0.287 |     0.291 | 0.27  |
| Full transformer, long text, no length/position          | fair comparison | 5.3% [2.7%, 8.6%]   |     0.006 |  0.218 |     0.223 | 0.225 |
| Masked transformer, long text, no length/position        | fair comparison | 10.6% [7.5%, 13.8%] |     0.048 |  0.298 |     0.281 | 0.282 |
| MLP, long text, no length/position                       | fair comparison | 7.0% [4.2%, 10.4%]  |     0.014 |  0.254 |     0.232 | 0.244 |
| Full transformer, style-normalized, no length/position   | fair comparison | 7.0% [4.2%, 9.9%]   |     0.003 |  0.226 |     0.251 | 0.233 |
| Masked transformer, style-normalized, no length/position | fair comparison | 9.8% [6.8%, 12.9%]  |     0.031 |  0.306 |     0.289 | 0.275 |
| MLP, style-normalized, no length/position                | fair comparison | 5.3% [2.8%, 8.3%]   |     0.013 |  0.238 |     0.237 | 0.228 |
| TF-IDF, short text                                       | fair comparison | 3.9% [1.1%, 6.7%]   |           |  0.341 |     0.149 | 0.25  |
| TF-IDF, long text                                        | fair comparison | 1.7% [0.0%, 3.8%]   |           |  0.193 |     0.119 | 0.197 |
| TF-IDF, style-normalized                                 | fair comparison | 3.9% [1.6%, 6.7%]   |           |  0.171 |     0.275 | 0.196 |
| LightGBM (fair comparison)                               | fair comparison | 11.6% [7.5%, 16.8%] |           |  0.387 |     0.265 | 0.316 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   |   mcnemar_p_s0 | only_first/second_right_s1   |   mcnemar_p_s1 | only_first/second_right_s2   |   mcnemar_p_s2 |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|---------------:|:-----------------------------|---------------:|:-----------------------------|---------------:|
| Full transformer, short text vs Masked transformer, short text                                                     |      0.035  |       0.0087 |       0.0637 | 18/12                        |         0.3616 | 13/7                         |         0.2632 | 12/5                         |         0.1435 |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0018 |      -0.0412 |       0.0353 | 15/9                         |         0.3075 | 23/23                        |         1      | 11/18                        |         0.2649 |
| Full transformer, long text vs Masked transformer, long text                                                       |     -0.0074 |      -0.0356 |       0.019  | 10/9                         |         1      | 12/6                         |         0.2379 | 2/13                         |         0.0074 |
| Full transformer, long text vs MLP, long text                                                                      |      0.0018 |      -0.0272 |       0.0288 | 12/11                        |         1      | 14/14                        |         1      | 5/5                          |         1      |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |      0.0037 |      -0.0214 |       0.0275 | 13/6                         |         0.1671 | 5/7                          |         0.7744 | 12/15                        |         0.7011 |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.011  |      -0.0523 |       0.0259 | 18/16                        |         0.8642 | 7/17                         |         0.0639 | 14/12                        |         0.845  |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |     -0.0529 |      -0.0848 |      -0.0226 | 5/25                         |         0.0003 | 5/6                          |         1      | 4/12                         |         0.0768 |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |     -0.0175 |      -0.0436 |       0.0055 | 3/8                          |         0.2266 | 2/7                          |         0.1797 | 4/4                          |         1      |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |     -0.0276 |      -0.0562 |       0.0019 | 9/13                         |         0.5235 | 6/6                          |         1      | 6/17                         |         0.0347 |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |      0.0166 |      -0.009  |       0.0403 | 9/4                          |         0.2668 | 8/6                          |         0.7905 | 5/3                          |         0.7266 |
| Full transformer, short text vs TF-IDF, short text                                                                 |      0.0792 |       0.0398 |       0.1186 | 25/7                         |         0.0021 | 21/5                         |         0.0025 | 13/4                         |         0.049  |
| MLP, short text vs TF-IDF, short text                                                                              |      0.081  |       0.0396 |       0.1268 | 18/6                         |         0.0227 | 20/4                         |         0.0015 | 21/5                         |         0.0025 |
| Full transformer, long text vs TF-IDF, long text                                                                   |      0.0626 |       0.0374 |       0.0922 | 17/2                         |         0.0007 | 14/2                         |         0.0042 | 9/2                          |         0.0654 |
| MLP, long text vs TF-IDF, long text                                                                                |      0.0608 |       0.0322 |       0.0942 | 16/2                         |         0.0013 | 15/3                         |         0.0075 | 9/2                          |         0.0654 |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |      0.0424 |       0.0091 |       0.0734 | 18/6                         |         0.0227 | 9/6                          |         0.6072 | 13/5                         |         0.0963 |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |      0.0534 |       0.0153 |       0.0939 | 15/5                         |         0.0414 | 19/6                         |         0.0146 | 12/6                         |         0.2379 |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |      0.0018 |      -0.0549 |       0.0536 | 22/18                        |         0.6358 | 21/19                        |         0.8746 | 14/19                        |         0.4869 |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |     -0.0368 |      -0.0904 |       0.011  | 16/19                        |         0.7359 | 12/18                        |         0.3616 | 7/18                         |         0.0433 |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |     -0.035  |      -0.0885 |       0.0126 | 17/19                        |         0.8679 | 7/18                         |         0.0433 | 14/20                        |         0.3915 |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |     -0.0631 |      -0.1169 |      -0.0154 | 6/19                         |         0.0146 | 8/19                         |         0.0522 | 8/19                         |         0.0522 |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |     -0.046  |      -0.1048 |      -0      | 10/19                        |         0.136  | 11/19                        |         0.2005 | 10/18                        |         0.1849 |