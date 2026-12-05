# Results on the `val` split (721 runs, 301 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 26.2% [23.2%, 28.5%] |           |  0.694 |     0.6   | 0.501 |
| First step                | heuristic           | 6.5% [4.6%, 8.8%]    |           |  0.606 |     0.387 | 0.376 |
| Last step                 | heuristic           | 46.3% [39.2%, 52.0%] |           |  0.76  |     0.642 | 0.627 |
| First tool error          | heuristic           | 34.8% [29.1%, 40.0%] |           |  0.632 |     0.639 | 0.544 |
| Positional prior          | heuristic           | 45.7% [38.6%, 51.4%] |           |  0.706 |     0.641 | 0.61  |
| Logistic regression       | per-step features   | 52.7% [45.4%, 59.1%] |           |  0.821 |     0.728 | 0.69  |
| LightGBM LambdaRank       | per-step features   | 78.8% [75.4%, 82.2%] |           |  0.956 |     0.922 | 0.873 |
| TF-IDF step text (LR)     | per-step text       | 90.8% [88.0%, 93.6%] |           |  0.983 |     0.931 | 0.947 |
| Per-step MLP (no context) | per-step embeddings | 83.9% [80.7%, 87.2%] |     0.011 |  0.959 |     0.895 | 0.901 |
| Hierarchical transformer  | whole-run context   | 75.0% [70.8%, 79.1%] |     0.017 |  0.934 |     0.847 | 0.846 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.0888 |      -0.1145 |      -0.064  | 19/104                       | <0.0001        | 39/96                        | <0.0001        | 34/84                        | <0.0001        |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |     -0.0379 |      -0.0778 |       0.0058 | 76/116                       | 0.0048         | 77/104                       | 0.0530         | 78/93                        | 0.2843         |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.2607 |       0.2006 |       0.3233 |                              |                |                              |                |                              |                | 207/19                    | <0.0001     |
| Logistic regression vs TF-IDF step text (LR)          |     -0.3814 |      -0.4604 |      -0.3145 |                              |                |                              |                |                              |                | 13/288                    | <0.0001     |
| Hierarchical transformer vs TF-IDF step text (LR)     |     -0.1586 |      -0.2033 |      -0.1161 | 20/147                       | <0.0001        | 25/139                       | <0.0001        | 27/129                       | <0.0001        |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |     -0.0698 |      -0.1002 |      -0.0412 | 27/69                        | <0.0001        | 24/81                        | <0.0001        | 23/75                        | <0.0001        |                           |             |

## Top-1 by framework

| framework   |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| alfagent    |     65 |         0.033 |              0     |                 0     |                 0.723 |                   0.985 |                       0.8   |                      0.631 |
| dylan       |     17 |         0.094 |              0     |                 0.059 |                 0.412 |                   0.588 |                       0.49  |                      0.471 |
| macnet      |     43 |         0.372 |              0     |                 0.558 |                 1     |                   0.907 |                       0.907 |                      0.713 |
| mathchat    |    136 |         0.224 |              0.689 |                 0.676 |                 0.985 |                   0.904 |                       0.882 |                      0.792 |
| metagpt     |     12 |         0.333 |              0     |                 0.917 |                 0.917 |                   0.583 |                       0.917 |                      0.917 |
| smolagents  |    448 |         0.301 |              0.526 |                 0.562 |                 0.728 |                   0.92  |                       0.836 |                      0.764 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |    502 |              0.6   |                 0.677 |                 0.875 |                   0.948 |                       0.924 |                      0.857 |
| 6-10  |    121 |              0.207 |                 0.314 |                 0.512 |                   0.777 |                       0.592 |                      0.466 |
| 11-20 |     27 |              0.056 |                 0.037 |                 0.519 |                   0.593 |                       0.42  |                      0.309 |
| 21-40 |     71 |              0.023 |                 0.014 |                 0.746 |                   0.972 |                       0.812 |                      0.643 |
| 41+   |      0 |            nan     |               nan     |               nan     |                 nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     395 |             0.278 |             0.98  |
| Logistic regression       |     341 |             0.352 |             0.771 |
| LightGBM LambdaRank       |     153 |             0.379 |             0.614 |
| TF-IDF step text (LR)     |      66 |             0.197 |             0.848 |
| Per-step MLP (no context) |     108 |             0.102 |             0.333 |
| Hierarchical transformer  |     193 |             0.135 |             0.425 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9839512299269614,
 "auroc_same_kind(action)": 0.9916910648120028,
 "auroc_by_framework": {
  "alfagent": 1.0,
  "dylan": 0.899,
  "macnet": 0.881,
  "mathchat": 0.986,
  "metagpt": 0.635,
  "smolagents": 0.977
 }
}
```
Terms most indicative of an injected step: thought ll, boxed, thought to, that, df, thought since, since, ll, since the, the, yields, final_answer, based on, code web_search, based, before, already, placement, keeps, it

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:---------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 76.4% [72.9%, 80.0%] |     0.034 |  0.943 |     0.855 | 0.857 |
| Masked transformer, short text                           | fair comparison | 78.3% [74.7%, 81.6%] |     0.024 |  0.947 |     0.857 | 0.87  |
| MLP, short text                                          | fair comparison | 81.4% [78.0%, 84.8%] |     0.013 |  0.965 |     0.879 | 0.891 |
| Full transformer, long text                              | fair comparison | 78.6% [75.0%, 82.3%] |     0.007 |  0.951 |     0.862 | 0.871 |
| Masked transformer, long text                            | fair comparison | 79.1% [75.3%, 82.9%] |     0.006 |  0.947 |     0.862 | 0.873 |
| MLP, long text                                           | fair comparison | 84.0% [80.8%, 87.5%] |     0.004 |  0.961 |     0.897 | 0.904 |
| Full transformer, style-normalized                       | fair comparison | 76.8% [72.3%, 80.8%] |     0.039 |  0.935 |     0.851 | 0.857 |
| Masked transformer, style-normalized                     | fair comparison | 76.0% [71.9%, 80.0%] |     0.016 |  0.937 |     0.845 | 0.853 |
| MLP, style-normalized                                    | fair comparison | 84.2% [81.2%, 87.8%] |     0.009 |  0.954 |     0.896 | 0.901 |
| Full transformer, long text, no length/position          | fair comparison | 82.2% [78.8%, 85.9%] |     0.014 |  0.949 |     0.879 | 0.89  |
| Masked transformer, long text, no length/position        | fair comparison | 80.4% [77.0%, 84.1%] |     0.002 |  0.941 |     0.871 | 0.878 |
| MLP, long text, no length/position                       | fair comparison | 82.8% [79.1%, 86.5%] |     0.003 |  0.938 |     0.887 | 0.892 |
| Full transformer, style-normalized, no length/position   | fair comparison | 79.1% [75.2%, 83.2%] |     0.01  |  0.939 |     0.852 | 0.87  |
| Masked transformer, style-normalized, no length/position | fair comparison | 77.9% [74.2%, 81.9%] |     0.019 |  0.938 |     0.849 | 0.864 |
| MLP, style-normalized, no length/position                | fair comparison | 81.4% [77.6%, 85.8%] |     0.015 |  0.943 |     0.863 | 0.884 |
| TF-IDF, short text                                       | fair comparison | 89.3% [86.7%, 92.0%] |           |  0.977 |     0.926 | 0.938 |
| TF-IDF, long text                                        | fair comparison | 89.5% [86.4%, 92.7%] |           |  0.981 |     0.924 | 0.939 |
| TF-IDF, style-normalized                                 | fair comparison | 88.3% [85.4%, 91.3%] |           |  0.975 |     0.917 | 0.93  |
| LightGBM (fair comparison)                               | fair comparison | 75.9% [72.0%, 79.8%] |           |  0.946 |     0.886 | 0.856 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|
| Full transformer, short text vs Masked transformer, short text                                                     |     -0.019  |      -0.0359 |      -0.0019 | 42/100                       | <0.0001        | 58/45                        | 0.2369         | 47/43                        | 0.7520         |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0504 |      -0.0728 |      -0.029  | 40/109                       | <0.0001        | 40/73                        | 0.0025         | 47/54                        | 0.5507         |
| Full transformer, long text vs Masked transformer, long text                                                       |     -0.0046 |      -0.0219 |       0.0116 | 33/44                        | 0.2543         | 41/34                        | 0.4887         | 41/47                        | 0.5943         |
| Full transformer, long text vs MLP, long text                                                                      |     -0.0541 |      -0.0734 |      -0.035  | 22/67                        | <0.0001        | 24/57                        | 0.0003         | 27/66                        | <0.0001        |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |      0.0083 |      -0.0097 |       0.0278 | 37/72                        | 0.0010         | 49/26                        | 0.0106         | 60/30                        | 0.0021         |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.0744 |      -0.1059 |      -0.0458 | 23/114                       | <0.0001        | 31/57                        | 0.0073         | 25/69                        | <0.0001        |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |      0.0171 |       0.0023 |       0.0324 | 39/17                        | 0.0046         | 28/20                        | 0.3123         | 19/12                        | 0.2810         |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |     -0.0069 |      -0.018  |       0.0028 | 17/12                        | 0.4583         | 17/25                        | 0.2800         | 14/26                        | 0.0807         |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |      0.0111 |      -0.0025 |       0.0261 | 29/31                        | 0.8974         | 23/13                        | 0.1325         | 38/22                        | 0.0519         |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |     -0.0236 |      -0.0378 |      -0.0098 | 14/37                        | 0.0018         | 17/34                        | 0.0241         | 23/34                        | 0.1849         |
| Full transformer, short text vs TF-IDF, short text                                                                 |     -0.1297 |      -0.1654 |      -0.0955 | 23/143                       | <0.0001        | 27/110                       | <0.0001        | 23/97                        | <0.0001        |
| MLP, short text vs TF-IDF, short text                                                                              |     -0.0793 |      -0.1159 |      -0.0449 | 32/83                        | <0.0001        | 36/86                        | <0.0001        | 32/99                        | <0.0001        |
| Full transformer, long text vs TF-IDF, long text                                                                   |     -0.1089 |      -0.1478 |      -0.071  | 24/105                       | <0.0001        | 27/99                        | <0.0001        | 30/111                       | <0.0001        |
| MLP, long text vs TF-IDF, long text                                                                                |     -0.0548 |      -0.0883 |      -0.0179 | 39/75                        | 0.0010         | 38/77                        | 0.0004         | 37/79                        | 0.0001         |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |     -0.1156 |      -0.1631 |      -0.0758 | 24/139                       | <0.0001        | 31/94                        | <0.0001        | 27/99                        | <0.0001        |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.0411 |      -0.0696 |      -0.0097 | 41/65                        | 0.0250         | 37/74                        | 0.0006         | 37/65                        | 0.0072         |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |      0.0051 |      -0.0346 |       0.0432 | 83/107                       | 0.0949         | 102/89                       | 0.3853         | 102/80                       | 0.1193         |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |      0.0277 |      -0.0108 |       0.0638 | 96/79                        | 0.2264         | 93/67                        | 0.0478         | 97/80                        | 0.2290         |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |      0.0092 |      -0.0282 |       0.046  | 82/107                       | 0.0806         | 101/74                       | 0.0491         | 94/76                        | 0.1921         |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |      0.0629 |       0.025  |       0.1019 | 99/42                        | <0.0001        | 99/59                        | 0.0018         | 95/56                        | 0.0019         |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |      0.0319 |      -0.0057 |       0.0713 | 107/78                       | 0.0392         | 103/88                       | 0.3111         | 101/76                       | 0.0709         |