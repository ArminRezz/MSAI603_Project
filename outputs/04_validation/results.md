# Results on the `validation` split (721 runs, 301 task groups)

| model                    | family             | top-1 [95% CI]       | seed sd   |   top3 |   within1 |   mrr |
|:-------------------------|:-------------------|:---------------------|:----------|-------:|----------:|------:|
| Random step              | heuristic          | 26.2% [23.2%, 28.5%] |           |  0.694 |     0.6   | 0.501 |
| First step               | heuristic          | 6.5% [4.6%, 8.8%]    |           |  0.606 |     0.387 | 0.376 |
| Last step                | heuristic          | 46.3% [39.2%, 52.0%] |           |  0.76  |     0.642 | 0.627 |
| First tool error         | heuristic          | 34.8% [29.1%, 40.0%] |           |  0.632 |     0.639 | 0.544 |
| Positional prior         | heuristic          | 45.7% [38.6%, 51.4%] |           |  0.706 |     0.641 | 0.61  |
| Logistic regression      | per-step features  | 51.5% [44.0%, 57.8%] |           |  0.818 |     0.724 | 0.683 |
| LightGBM LambdaRank      | per-step features  | 78.1% [74.6%, 81.4%] |           |  0.951 |     0.908 | 0.869 |
| TF-IDF                   | per-step text      | 90.8% [88.1%, 93.6%] |           |  0.982 |     0.929 | 0.947 |
| Per-step MLP             | one step at a time | 83.3% [80.1%, 86.6%] | 0.003     |  0.963 |     0.892 | 0.9   |
| Hierarchical transformer | whole run          | 76.5% [72.9%, 80.2%] | 0.010     |  0.934 |     0.861 | 0.855 |

## Paired comparisons (same runs)

| comparison                                      |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP        |     -0.0675 |      -0.0897 |      -0.0457 | 29/88                        | <0.0001        | 33/80                        | <0.0001        | 36/76                        | 0.0002         |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank |     -0.0157 |      -0.0527 |       0.0203 | 77/96                        | 0.1710         | 84/95                        | 0.4549         | 81/85                        | 0.8160         |                           |             |
| LightGBM LambdaRank vs Logistic regression      |      0.2663 |       0.2046 |       0.3346 |                              |                |                              |                |                              |                | 212/20                    | <0.0001     |
| Logistic regression vs TF-IDF                   |     -0.3939 |      -0.4706 |      -0.328  |                              |                |                              |                |                              |                | 12/296                    | <0.0001     |
| Hierarchical transformer vs TF-IDF              |     -0.1433 |      -0.1773 |      -0.11   | 21/132                       | <0.0001        | 23/126                       | <0.0001        | 24/120                       | <0.0001        |                           |             |
| Per-step MLP vs TF-IDF                          |     -0.0758 |      -0.1055 |      -0.0457 | 31/83                        | <0.0001        | 26/82                        | <0.0001        | 28/84                        | <0.0001        |                           |             |

## Top-1 by framework

| framework   |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |   Per-step MLP |   Hierarchical transformer |
|:------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|---------:|---------------:|---------------------------:|
| alfagent    |     65 |         0.033 |              0     |                 0.015 |                 0.769 |    0.969 |          0.79  |                      0.749 |
| dylan       |     17 |         0.094 |              0     |                 0.059 |                 0.412 |    0.647 |          0.667 |                      0.51  |
| macnet      |     43 |         0.372 |              0     |                 0.605 |                 0.953 |    0.93  |          0.915 |                      0.783 |
| mathchat    |    136 |         0.224 |              0.689 |                 0.676 |                 0.963 |    0.897 |          0.858 |                      0.801 |
| metagpt     |     12 |         0.333 |              0     |                 0.917 |                 0.917 |    0.417 |          0.917 |                      0.917 |
| smolagents  |    448 |         0.301 |              0.526 |                 0.536 |                 0.721 |    0.924 |          0.827 |                      0.76  |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |   Per-step MLP |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|---------:|---------------:|---------------------------:|
| 1-5   |    502 |              0.6   |                 0.677 |                 0.869 |    0.942 |          0.914 |                      0.867 |
| 6-10  |    121 |              0.207 |                 0.231 |                 0.488 |    0.802 |          0.584 |                      0.438 |
| 11-20 |     27 |              0.056 |                 0.037 |                 0.444 |    0.63  |          0.519 |                      0.358 |
| 21-40 |     71 |              0.023 |                 0.028 |                 0.789 |    0.958 |          0.803 |                      0.761 |
| 41+   |      0 |            nan     |               nan     |               nan     |  nan     |        nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                          |   wrong |   one_after_label |   any_after_label |
|:-------------------------|--------:|------------------:|------------------:|
| Positional prior         |     395 |             0.278 |             0.98  |
| Logistic regression      |     350 |             0.374 |             0.791 |
| LightGBM LambdaRank      |     158 |             0.335 |             0.614 |
| TF-IDF                   |      66 |             0.197 |             0.848 |
| Per-step MLP             |     118 |             0.085 |             0.347 |
| Hierarchical transformer |     177 |             0.153 |             0.401 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9838877909618474,
 "auroc_same_kind(action)": 0.9915817287250198,
 "auroc_by_framework": {
  "alfagent": 1.0,
  "dylan": 0.903,
  "macnet": 0.886,
  "mathchat": 0.986,
  "metagpt": 0.639,
  "smolagents": 0.977
 }
}
```
Terms most indicative of an injected step: thought ll, that, df, boxed, thought to, thought since, since, ll, the, since the, confident, yields, am confident, before, code web_search, final_answer, placement, already, so, that the