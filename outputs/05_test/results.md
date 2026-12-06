# Results on the `test` split (746 runs, 307 task groups)

| model                    | family             | top-1 [95% CI]       | seed sd   |   top3 |   within1 |   mrr |
|:-------------------------|:-------------------|:---------------------|:----------|-------:|----------:|------:|
| Random step              | heuristic          | 26.2% [24.9%, 27.6%] |           |  0.702 |     0.599 | 0.506 |
| First step               | heuristic          | 5.5% [3.4%, 7.7%]    |           |  0.547 |     0.319 | 0.357 |
| Last step                | heuristic          | 48.0% [44.0%, 52.3%] |           |  0.787 |     0.665 | 0.649 |
| First tool error         | heuristic          | 39.9% [35.8%, 44.4%] |           |  0.678 |     0.672 | 0.585 |
| Positional prior         | heuristic          | 47.8% [43.8%, 52.0%] |           |  0.697 |     0.666 | 0.627 |
| Logistic regression      | per-step features  | 53.8% [50.0%, 57.7%] |           |  0.842 |     0.725 | 0.702 |
| LightGBM LambdaRank      | per-step features  | 73.7% [69.9%, 77.8%] |           |  0.94  |     0.883 | 0.84  |
| TF-IDF                   | per-step text      | 90.3% [87.3%, 93.1%] |           |  0.98  |     0.93  | 0.943 |
| Per-step MLP             | one step at a time | 80.1% [76.3%, 83.7%] | 0.009     |  0.952 |     0.895 | 0.878 |
| Hierarchical transformer | whole run          | 73.6% [70.0%, 77.4%] | 0.003     |  0.933 |     0.867 | 0.84  |

## Paired comparisons (same runs)

| comparison                                      |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP        |     -0.0643 |      -0.0917 |      -0.0398 | 41/96                        | <0.0001        | 37/84                        | <0.0001        | 39/81                        | 0.0002         |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank |     -0.0009 |      -0.0395 |       0.0334 | 90/92                        | 0.9409         | 94/92                        | 0.9416         | 89/91                        | 0.9406         |                           |             |
| LightGBM LambdaRank vs Logistic regression      |      0.1997 |       0.1572 |       0.2404 |                              |                |                              |                |                              |                | 191/42                    | <0.0001     |
| Logistic regression vs TF-IDF                   |     -0.366  |      -0.4092 |      -0.3177 |                              |                |                              |                |                              |                | 10/283                    | <0.0001     |
| Hierarchical transformer vs TF-IDF              |     -0.1671 |      -0.1971 |      -0.1352 | 17/143                       | <0.0001        | 23/145                       | <0.0001        | 23/149                       | <0.0001        |                           |             |
| Per-step MLP vs TF-IDF                          |     -0.1028 |      -0.1336 |      -0.0726 | 25/96                        | <0.0001        | 26/101                       | <0.0001        | 20/104                       | <0.0001        |                           |             |

## Top-1 by framework

| framework   |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |   Per-step MLP |   Hierarchical transformer |
|:------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|---------:|---------------:|---------------------------:|
| alfagent    |     34 |         0.033 |              0     |                 0.029 |                 0.794 |    1     |          0.863 |                      0.765 |
| dylan       |     20 |         0.094 |              0     |                 0.1   |                 0.4   |    0.7   |          0.517 |                      0.333 |
| macnet      |     37 |         0.378 |              0     |                 0.514 |                 0.892 |    0.838 |          0.658 |                      0.766 |
| mathchat    |     94 |         0.237 |              0.809 |                 0.819 |                 0.968 |    0.947 |          0.879 |                      0.83  |
| metagpt     |     13 |         0.333 |              0     |                 0.692 |                 0.692 |    0.538 |          0.692 |                      0.692 |
| smolagents  |    548 |         0.276 |              0.512 |                 0.535 |                 0.697 |    0.911 |          0.806 |                      0.732 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |   Per-step MLP |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|---------:|---------------:|---------------------------:|
| 1-5   |    516 |              0.641 |                 0.698 |                 0.839 |    0.952 |          0.901 |                      0.851 |
| 6-10  |    159 |              0.151 |                 0.22  |                 0.491 |    0.786 |          0.551 |                      0.461 |
| 11-20 |     37 |              0.041 |                 0.135 |                 0.324 |    0.649 |          0.423 |                      0.297 |
| 21-40 |     34 |              0     |                 0.029 |                 0.794 |    1     |          0.863 |                      0.765 |
| 41+   |      0 |            nan     |               nan     |               nan     |  nan     |        nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                          |   wrong |   one_after_label |   any_after_label |
|:-------------------------|--------:|------------------:|------------------:|
| Positional prior         |     391 |             0.312 |             0.992 |
| Logistic regression      |     345 |             0.348 |             0.855 |
| LightGBM LambdaRank      |     196 |             0.25  |             0.561 |
| TF-IDF                   |      72 |             0.181 |             0.778 |
| Per-step MLP             |     143 |             0.168 |             0.399 |
| Hierarchical transformer |     198 |             0.152 |             0.429 |