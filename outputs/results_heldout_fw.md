# Results on the `heldout_fw` split (392 runs, 140 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 22.6% [20.9%, 24.4%] |           |  0.673 |     0.489 | 0.469 |
| First step                | heuristic           | 11.7% [9.1%, 14.4%]  |           |  0.638 |     0.202 | 0.36  |
| Last step                 | heuristic           | 60.7% [55.2%, 66.7%] |           |  0.75  |     0.709 | 0.711 |
| First tool error          | heuristic           | 56.4% [50.4%, 63.4%] |           |  0.732 |     0.691 | 0.676 |
| Positional prior          | heuristic           | 59.9% [54.3%, 65.9%] |           |  0.802 |     0.713 | 0.717 |
| Logistic regression       | per-step features   | 55.4% [49.6%, 61.6%] |           |  0.747 |     0.702 | 0.683 |
| LightGBM LambdaRank       | per-step features   | 71.7% [66.1%, 77.6%] |           |  0.86  |     0.793 | 0.805 |
| TF-IDF step text (LR)     | per-step text       | 79.8% [75.5%, 84.6%] |           |  0.918 |     0.858 | 0.863 |
| Per-step MLP (no context) | per-step embeddings | 64.6% [58.3%, 70.9%] |     0.012 |  0.796 |     0.753 | 0.745 |
| Hierarchical transformer  | whole-run context   | 58.9% [52.5%, 65.6%] |     0.023 |  0.795 |     0.701 | 0.713 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.057  |      -0.0922 |      -0.0252 | 18/35                        | 0.0270         | 20/46                        | 0.0019         | 17/41                        | 0.0022         |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |     -0.1276 |      -0.1667 |      -0.0899 | 22/62                        | <0.0001        | 17/75                        | <0.0001        | 13/65                        | <0.0001        |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.1633 |       0.1218 |       0.2056 |                              |                |                              |                |                              |                | 73/9                      | <0.0001     |
| Logistic regression vs TF-IDF step text (LR)          |     -0.2449 |      -0.2907 |      -0.1985 |                              |                |                              |                |                              |                | 4/100                     | <0.0001     |
| Hierarchical transformer vs TF-IDF step text (LR)     |     -0.2092 |      -0.2629 |      -0.1572 | 11/83                        | <0.0001        | 10/100                       | <0.0001        | 9/93                         | <0.0001        |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |     -0.1522 |      -0.1994 |      -0.1111 | 5/60                         | <0.0001        | 4/68                         | <0.0001        | 5/65                         | <0.0001        |                           |             |

## Top-1 by framework

| framework    |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:-------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| magentic-one |    392 |         0.226 |              0.599 |                 0.554 |                 0.717 |                   0.798 |                       0.646 |                      0.589 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |    233 |              0.841 |                 0.798 |                 0.897 |                   0.914 |                       0.847 |                      0.79  |
| 6-10  |     99 |              0.263 |                 0.212 |                 0.556 |                   0.697 |                       0.478 |                      0.404 |
| 11-20 |     57 |              0.228 |                 0.175 |                 0.298 |                   0.526 |                       0.152 |                      0.111 |
| 21-40 |      3 |              0     |                 0     |                 0     |                   0.333 |                       0     |                      0.222 |
| 41+   |      0 |            nan     |               nan     |               nan     |                 nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     160 |             0.206 |             0.9   |
| Logistic regression       |     175 |             0.217 |             0.794 |
| LightGBM LambdaRank       |     111 |             0.171 |             0.523 |
| TF-IDF step text (LR)     |      79 |             0.253 |             0.848 |
| Per-step MLP (no context) |     134 |             0.172 |             0.41  |
| Hierarchical transformer  |     151 |             0.146 |             0.338 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9147512431368486,
 "auroc_same_kind(agent)": 0.9147512431368486,
 "auroc_by_framework": {
  "magentic-one": 0.915
 }
}
```
Terms most indicative of an injected step: thought ll, that, df, boxed, thought to, thought since, since, ll, the, since the, confident, yields, before, code web_search, am confident, final_answer, placement, already, that the, so

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:---------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 59.8% [53.2%, 66.5%] |     0.001 |  0.795 |     0.71  | 0.717 |
| Masked transformer, short text                           | fair comparison | 56.0% [49.8%, 62.4%] |     0.032 |  0.735 |     0.681 | 0.682 |
| MLP, short text                                          | fair comparison | 61.1% [54.6%, 67.9%] |     0.03  |  0.781 |     0.724 | 0.721 |
| Full transformer, long text                              | fair comparison | 60.4% [54.5%, 66.8%] |     0.037 |  0.798 |     0.719 | 0.721 |
| Masked transformer, long text                            | fair comparison | 54.4% [48.6%, 60.5%] |     0.027 |  0.75  |     0.653 | 0.677 |
| MLP, long text                                           | fair comparison | 60.9% [55.2%, 66.7%] |     0.027 |  0.793 |     0.704 | 0.725 |
| Full transformer, style-normalized                       | fair comparison | 57.8% [51.2%, 64.7%] |     0.015 |  0.779 |     0.701 | 0.702 |
| Masked transformer, style-normalized                     | fair comparison | 55.5% [49.6%, 61.5%] |     0.024 |  0.751 |     0.677 | 0.684 |
| MLP, style-normalized                                    | fair comparison | 59.9% [54.0%, 65.9%] |     0.03  |  0.787 |     0.699 | 0.716 |
| Full transformer, long text, no length/position          | fair comparison | 59.7% [54.0%, 65.5%] |     0.01  |  0.759 |     0.685 | 0.708 |
| Masked transformer, long text, no length/position        | fair comparison | 63.2% [57.8%, 68.7%] |     0.03  |  0.789 |     0.728 | 0.736 |
| MLP, long text, no length/position                       | fair comparison | 62.9% [57.3%, 68.9%] |     0.024 |  0.804 |     0.711 | 0.735 |
| Full transformer, style-normalized, no length/position   | fair comparison | 54.1% [48.3%, 60.2%] |     0.004 |  0.741 |     0.653 | 0.673 |
| Masked transformer, style-normalized, no length/position | fair comparison | 55.2% [49.3%, 61.3%] |     0.011 |  0.741 |     0.659 | 0.676 |
| MLP, style-normalized, no length/position                | fair comparison | 58.8% [53.1%, 65.0%] |     0.019 |  0.748 |     0.687 | 0.699 |
| TF-IDF, short text                                       | fair comparison | 78.8% [74.8%, 83.4%] |           |  0.898 |     0.853 | 0.855 |
| TF-IDF, long text                                        | fair comparison | 79.1% [74.6%, 84.1%] |           |  0.911 |     0.856 | 0.858 |
| TF-IDF, style-normalized                                 | fair comparison | 76.3% [71.8%, 81.3%] |           |  0.895 |     0.839 | 0.839 |
| LightGBM (fair comparison)                               | fair comparison | 71.7% [65.9%, 77.8%] |           |  0.86  |     0.783 | 0.802 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|
| Full transformer, short text vs Masked transformer, short text                                                     |      0.0374 |       0.009  |       0.0652 | 30/27                        | 0.7914         | 45/16                        | 0.0003         | 37/25                        | 0.1619         |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0128 |      -0.0354 |       0.0108 | 21/21                        | 1.0000         | 15/33                        | 0.0133         | 26/23                        | 0.7754         |
| Full transformer, long text vs Masked transformer, long text                                                       |      0.0595 |       0.0268 |       0.0921 | 57/20                        | <0.0001        | 33/38                        | 0.6353         | 53/15                        | <0.0001        |
| Full transformer, long text vs MLP, long text                                                                      |     -0.0051 |      -0.0344 |       0.022  | 37/22                        | 0.0674         | 29/42                        | 0.1539         | 21/29                        | 0.3222         |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |      0.023  |      -0.0085 |       0.0529 | 34/22                        | 0.1409         | 44/25                        | 0.0295         | 31/35                        | 0.7122         |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.0204 |      -0.0523 |       0.0106 | 16/30                        | 0.0541         | 34/32                        | 0.9022         | 31/43                        | 0.2007         |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |     -0.0349 |      -0.0622 |      -0.0085 | 15/23                        | 0.2559         | 34/44                        | 0.3082         | 13/36                        | 0.0014         |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |     -0.0323 |      -0.0544 |      -0.0101 | 9/32                         | 0.0004         | 18/27                        | 0.2327         | 5/11                         | 0.2101         |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |     -0.0111 |      -0.0283 |       0.007  | 14/16                        | 0.8555         | 40/44                        | 0.7436         | 16/23                        | 0.3368         |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |     -0.0468 |      -0.0751 |      -0.0219 | 26/38                        | 0.1686         | 32/51                        | 0.0475         | 6/30                         | <0.0001        |
| Full transformer, short text vs TF-IDF, short text                                                                 |     -0.1905 |      -0.2456 |      -0.1375 | 12/87                        | <0.0001        | 12/86                        | <0.0001        | 9/84                         | <0.0001        |
| MLP, short text vs TF-IDF, short text                                                                              |     -0.1777 |      -0.2281 |      -0.1272 | 8/83                         | <0.0001        | 8/64                         | <0.0001        | 8/86                         | <0.0001        |
| Full transformer, long text vs TF-IDF, long text                                                                   |     -0.1871 |      -0.237  |      -0.1389 | 11/74                        | <0.0001        | 10/100                       | <0.0001        | 12/79                        | <0.0001        |
| MLP, long text vs TF-IDF, long text                                                                                |     -0.182  |      -0.2287 |      -0.1369 | 5/83                         | <0.0001        | 10/87                        | <0.0001        | 8/67                         | <0.0001        |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |     -0.1845 |      -0.2373 |      -0.1319 | 15/81                        | <0.0001        | 16/89                        | <0.0001        | 14/92                        | <0.0001        |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.1641 |      -0.2075 |      -0.12   | 14/66                        | <0.0001        | 10/85                        | <0.0001        | 11/77                        | <0.0001        |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |     -0.119  |      -0.1646 |      -0.0734 | 18/65                        | <0.0001        | 20/66                        | <0.0001        | 19/66                        | <0.0001        |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |     -0.1131 |      -0.1571 |      -0.0688 | 25/59                        | 0.0003         | 18/79                        | <0.0001        | 22/60                        | <0.0001        |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |     -0.1386 |      -0.1886 |      -0.0886 | 18/66                        | <0.0001        | 19/74                        | <0.0001        | 19/79                        | <0.0001        |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |     -0.1199 |      -0.1595 |      -0.0792 | 17/64                        | <0.0001        | 11/62                        | <0.0001        | 15/58                        | <0.0001        |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |     -0.176  |      -0.2184 |      -0.1321 | 12/82                        | <0.0001        | 21/91                        | <0.0001        | 12/79                        | <0.0001        |