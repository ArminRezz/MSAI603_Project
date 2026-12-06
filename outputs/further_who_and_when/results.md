# Results on the `who_and_when` split (181 runs, 138 task groups)

| model                    | family             | top-1 [95% CI]      | seed sd   |   top3 |   within1 |   mrr |
|:-------------------------|:-------------------|:--------------------|:----------|-------:|----------:|------:|
| Random step              | heuristic          | 9.6% [9.0%, 10.4%]  |           |  0.289 |     0.269 | 0.271 |
| First step               | heuristic          | 11.6% [7.0%, 16.2%] |           |  0.376 |     0.304 | 0.324 |
| Last step                | heuristic          | 3.9% [1.1%, 6.7%]   |           |  0.177 |     0.138 | 0.212 |
| First tool error         | heuristic          | 11.6% [7.7%, 16.2%] |           |  0.298 |     0.331 | 0.296 |
| Positional prior         | heuristic          | 3.0% [1.1%, 5.3%]   |           |  0.251 |     0.14  | 0.224 |
| Logistic regression      | per-step features  | 5.5% [2.3%, 9.2%]   |           |  0.138 |     0.221 | 0.212 |
| LightGBM LambdaRank      | per-step features  | 7.2% [3.9%, 10.9%]  |           |  0.343 |     0.204 | 0.279 |
| TF-IDF                   | per-step text      | 4.4% [1.7%, 7.6%]   |           |  0.18  |     0.139 | 0.201 |
| Per-step MLP             | one step at a time | 7.9% [4.7%, 11.4%]  | 0.014     |  0.276 |     0.225 | 0.256 |
| Hierarchical transformer | whole run          | 7.4% [5.0%, 9.7%]   | 0.018     |  0.249 |     0.241 | 0.252 |

## Paired comparisons (same runs)

| comparison                                      |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP        |     -0.0055 |      -0.0435 |       0.0295 | 10/10                        | 1.0000         | 9/15                         | 0.3075         | 12/9                         | 0.6636         |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank |      0.0018 |      -0.0469 |       0.0466 | 11/12                        | 1.0000         | 11/13                        | 0.8388         | 17/13                        | 0.5847         |                           |             |
| LightGBM LambdaRank vs Logistic regression      |      0.0166 |      -0.033  |       0.0618 |                              |                |                              |                |                              |                | 11/8                      | 0.6476      |
| Logistic regression vs TF-IDF                   |      0.011  |      -0.0333 |       0.0529 |                              |                |                              |                |                              |                | 8/6                       | 0.7905      |
| Hierarchical transformer vs TF-IDF              |      0.0295 |      -0.0127 |       0.0682 | 12/8                         | 0.5034         | 11/8                         | 0.6476         | 17/8                         | 0.1078         |                           |             |
| Per-step MLP vs TF-IDF                          |      0.035  |      -0.0108 |       0.0815 | 10/6                         | 0.4545         | 16/7                         | 0.0931         | 13/7                         | 0.2632         |                           |             |

## Top-1 by framework

| framework      |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |   Per-step MLP |   Hierarchical transformer |
|:---------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|---------:|---------------:|---------------------------:|
| ww_algorithm   |    126 |         0.12  |              0.008 |                 0.063 |                 0.087 |    0.04  |          0.098 |                      0.093 |
| ww_handcrafted |     55 |         0.042 |              0.082 |                 0.036 |                 0.036 |    0.055 |          0.036 |                      0.03  |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |   Per-step MLP |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|---------:|---------------:|---------------------------:|
| 1-5   |      7 |              0.143 |                 0     |                 0     |    0.143 |          0     |                      0     |
| 6-10  |    123 |              0.016 |                 0.065 |                 0.098 |    0.049 |          0.1   |                      0.095 |
| 11-20 |     13 |              0.154 |                 0     |                 0     |    0     |          0     |                      0.103 |
| 21-40 |     12 |              0.042 |                 0     |                 0.083 |    0.083 |          0.083 |                      0.028 |
| 41+   |     26 |              0     |                 0.077 |                 0     |    0     |          0.038 |                      0     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                          |   wrong |   one_after_label |   any_after_label |
|:-------------------------|--------:|------------------:|------------------:|
| Positional prior         |     177 |             0.096 |             0.972 |
| Logistic regression      |     171 |             0.105 |             0.655 |
| LightGBM LambdaRank      |     168 |             0.095 |             0.655 |
| TF-IDF                   |     173 |             0.046 |             0.746 |
| Per-step MLP             |     169 |             0.118 |             0.503 |
| Hierarchical transformer |     169 |             0.077 |             0.544 |