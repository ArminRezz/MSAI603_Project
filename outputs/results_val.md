# Results on the `val` split (721 runs, 301 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 26.2% [23.2%, 28.5%] |           |  0.694 |     0.6   | 0.501 |
| First step                | heuristic           | 6.5% [4.6%, 8.8%]    |           |  0.606 |     0.387 | 0.376 |
| Last step                 | heuristic           | 46.3% [39.2%, 52.0%] |           |  0.76  |     0.642 | 0.627 |
| First tool error          | heuristic           | 34.8% [29.1%, 40.0%] |           |  0.632 |     0.639 | 0.544 |
| Positional prior          | heuristic           | 45.7% [38.6%, 51.4%] |           |  0.706 |     0.641 | 0.61  |
| Logistic regression       | per-step features   | 51.6% [44.2%, 57.9%] |           |  0.817 |     0.724 | 0.683 |
| LightGBM LambdaRank       | per-step features   | 78.4% [74.9%, 82.1%] |           |  0.954 |     0.902 | 0.872 |
| TF-IDF step text (LR)     | per-step text       | 91.0% [88.3%, 93.7%] |           |  0.982 |     0.929 | 0.947 |
| Per-step MLP (no context) | per-step embeddings | 83.1% [79.8%, 86.4%] |     0.015 |  0.959 |     0.891 | 0.898 |
| Hierarchical transformer  | whole-run context   | 77.2% [73.6%, 80.6%] |     0.021 |  0.945 |     0.862 | 0.862 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.0592 |      -0.0813 |      -0.0363 | 37/73                        | 0.0008         | 34/82                        | <0.0001        | 26/70                        | <0.0001        |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |     -0.012  |      -0.0471 |       0.0236 | 83/81                        | 0.9378         | 79/105                       | 0.0650         | 81/83                        | 0.9378         |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.2677 |       0.2128 |       0.3236 |                              |                |                              |                |                              |                | 213/20                    | <0.0001     |
| Logistic regression vs TF-IDF step text (LR)          |     -0.3939 |      -0.4699 |      -0.3269 |                              |                |                              |                |                              |                | 11/295                    | <0.0001     |
| Hierarchical transformer vs TF-IDF step text (LR)     |     -0.1382 |      -0.1714 |      -0.1041 | 24/113                       | <0.0001        | 25/142                       | <0.0001        | 24/117                       | <0.0001        |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |     -0.0791 |      -0.1114 |      -0.0479 | 24/77                        | <0.0001        | 26/95                        | <0.0001        | 24/73                        | <0.0001        |                           |             |

## Top-1 by framework

| framework   |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| alfagent    |     65 |         0.033 |              0     |                 0.015 |                 0.708 |                   0.969 |                       0.774 |                      0.744 |
| dylan       |     17 |         0.094 |              0     |                 0.059 |                 0.412 |                   0.647 |                       0.627 |                      0.627 |
| macnet      |     43 |         0.372 |              0     |                 0.605 |                 0.907 |                   0.93  |                       0.907 |                      0.783 |
| mathchat    |    136 |         0.224 |              0.689 |                 0.676 |                 0.971 |                   0.897 |                       0.855 |                      0.792 |
| metagpt     |     12 |         0.333 |              0     |                 0.917 |                 0.917 |                   0.5   |                       0.917 |                      0.861 |
| smolagents  |    448 |         0.301 |              0.526 |                 0.538 |                 0.737 |                   0.924 |                       0.83  |                      0.772 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |    502 |              0.6   |                 0.677 |                 0.873 |                   0.944 |                       0.918 |                      0.871 |
| 6-10  |    121 |              0.207 |                 0.24  |                 0.529 |                   0.802 |                       0.573 |                      0.438 |
| 11-20 |     27 |              0.056 |                 0.037 |                 0.407 |                   0.63  |                       0.469 |                      0.457 |
| 21-40 |     71 |              0.023 |                 0.028 |                 0.732 |                   0.958 |                       0.789 |                      0.761 |
| 41+   |      0 |            nan     |               nan     |               nan     |                 nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     395 |             0.278 |             0.98  |
| Logistic regression       |     349 |             0.372 |             0.788 |
| LightGBM LambdaRank       |     156 |             0.314 |             0.603 |
| TF-IDF step text (LR)     |      65 |             0.185 |             0.846 |
| Per-step MLP (no context) |     118 |             0.169 |             0.441 |
| Hierarchical transformer  |     154 |             0.162 |             0.448 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9839071124740649,
 "auroc_same_kind(action)": 0.991647937799915,
 "auroc_by_framework": {
  "alfagent": 1.0,
  "dylan": 0.9,
  "macnet": 0.884,
  "mathchat": 0.986,
  "metagpt": 0.632,
  "smolagents": 0.977
 }
}
```
Terms most indicative of an injected step: thought ll, that, df, boxed, thought to, thought since, since, ll, the, since the, confident, yields, before, code web_search, am confident, final_answer, placement, already, that the, so

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:---------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 76.0% [71.9%, 80.1%] |     0.03  |  0.941 |     0.85  | 0.855 |
| Masked transformer, short text                           | fair comparison | 78.8% [75.5%, 82.1%] |     0.025 |  0.945 |     0.863 | 0.872 |
| MLP, short text                                          | fair comparison | 81.4% [78.1%, 84.8%] |     0.004 |  0.96  |     0.882 | 0.889 |
| Full transformer, long text                              | fair comparison | 78.2% [74.4%, 81.7%] |     0.02  |  0.946 |     0.863 | 0.867 |
| Masked transformer, long text                            | fair comparison | 79.1% [75.8%, 82.4%] |     0.007 |  0.951 |     0.868 | 0.874 |
| MLP, long text                                           | fair comparison | 84.3% [81.1%, 87.8%] |     0.009 |  0.958 |     0.896 | 0.903 |
| Full transformer, style-normalized                       | fair comparison | 78.2% [74.8%, 82.1%] |     0.011 |  0.94  |     0.85  | 0.866 |
| Masked transformer, style-normalized                     | fair comparison | 79.0% [75.8%, 82.6%] |     0.014 |  0.949 |     0.855 | 0.872 |
| MLP, style-normalized                                    | fair comparison | 82.7% [79.4%, 86.3%] |     0.009 |  0.95  |     0.883 | 0.893 |
| Full transformer, long text, no length/position          | fair comparison | 81.6% [78.1%, 85.3%] |     0.006 |  0.947 |     0.876 | 0.886 |
| Masked transformer, long text, no length/position        | fair comparison | 82.4% [78.8%, 86.0%] |     0.003 |  0.94  |     0.887 | 0.889 |
| MLP, long text, no length/position                       | fair comparison | 83.0% [79.3%, 86.7%] |     0.003 |  0.944 |     0.889 | 0.894 |
| Full transformer, style-normalized, no length/position   | fair comparison | 80.8% [77.2%, 84.7%] |     0.015 |  0.941 |     0.86  | 0.879 |
| Masked transformer, style-normalized, no length/position | fair comparison | 80.2% [76.4%, 84.2%] |     0.01  |  0.938 |     0.858 | 0.875 |
| MLP, style-normalized, no length/position                | fair comparison | 82.8% [79.2%, 86.6%] |     0.002 |  0.945 |     0.87  | 0.891 |
| TF-IDF, short text                                       | fair comparison | 89.3% [86.7%, 92.0%] |           |  0.979 |     0.928 | 0.938 |
| TF-IDF, long text                                        | fair comparison | 90.6% [87.7%, 93.3%] |           |  0.979 |     0.926 | 0.944 |
| TF-IDF, style-normalized                                 | fair comparison | 89.0% [86.0%, 92.2%] |           |  0.976 |     0.921 | 0.934 |
| LightGBM (fair comparison)                               | fair comparison | 75.0% [71.2%, 78.9%] |           |  0.946 |     0.874 | 0.85  |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|
| Full transformer, short text vs Masked transformer, short text                                                     |     -0.0287 |      -0.049  |      -0.006  | 36/62                        | 0.0112         | 38/87                        | <0.0001        | 54/41                        | 0.2181         |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0541 |      -0.0803 |      -0.0317 | 34/66                        | 0.0018         | 26/89                        | <0.0001        | 34/56                        | 0.0263         |
| Full transformer, long text vs Masked transformer, long text                                                       |     -0.0088 |      -0.0271 |       0.0094 | 37/65                        | 0.0072         | 56/45                        | 0.3197         | 46/48                        | 0.9179         |
| Full transformer, long text vs MLP, long text                                                                      |     -0.061  |      -0.0796 |      -0.0407 | 17/81                        | <0.0001        | 35/58                        | 0.0220         | 31/76                        | <0.0001        |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |     -0.0079 |      -0.0285 |       0.0123 | 47/54                        | 0.5507         | 42/56                        | 0.1888         | 49/45                        | 0.7572         |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.0444 |      -0.07   |      -0.0195 | 30/77                        | <0.0001        | 35/57                        | 0.0280         | 28/55                        | 0.0040         |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |     -0.0083 |      -0.0233 |       0.0076 | 24/34                        | 0.2370         | 23/32                        | 0.2806         | 27/26                        | 1.0000         |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |     -0.0143 |      -0.0271 |      -0      | 24/34                        | 0.2370         | 21/34                        | 0.1048         | 12/20                        | 0.2153         |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |      0.006  |      -0.0051 |       0.0178 | 18/15                        | 0.7283         | 42/27                        | 0.0912         | 22/27                        | 0.5682         |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |     -0.0199 |      -0.0365 |      -0.0046 | 19/43                        | 0.0032         | 30/31                        | 1.0000         | 18/36                        | 0.0198         |
| Full transformer, short text vs TF-IDF, short text                                                                 |     -0.1331 |      -0.1787 |      -0.0943 | 24/109                       | <0.0001        | 21/141                       | <0.0001        | 31/112                       | <0.0001        |
| MLP, short text vs TF-IDF, short text                                                                              |     -0.0791 |      -0.115  |      -0.0458 | 29/82                        | <0.0001        | 34/91                        | <0.0001        | 29/88                        | <0.0001        |
| Full transformer, long text vs TF-IDF, long text                                                                   |     -0.1239 |      -0.1611 |      -0.0866 | 24/129                       | <0.0001        | 30/106                       | <0.0001        | 21/108                       | <0.0001        |
| MLP, long text vs TF-IDF, long text                                                                                |     -0.0629 |      -0.0952 |      -0.0258 | 33/74                        | <0.0001        | 27/80                        | <0.0001        | 36/78                        | 0.0001         |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |     -0.1082 |      -0.1412 |      -0.0755 | 20/107                       | <0.0001        | 23/98                        | <0.0001        | 23/95                        | <0.0001        |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.0638 |      -0.0915 |      -0.0346 | 33/73                        | 0.0001         | 30/83                        | <0.0001        | 33/78                        | <0.0001        |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |      0.0092 |      -0.0293 |       0.0509 | 100/83                       | 0.2368         | 91/109                       | 0.2292         | 103/82                       | 0.1412         |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |      0.0314 |      -0.0044 |       0.0689 | 93/86                        | 0.6539         | 105/69                       | 0.0078         | 98/73                        | 0.0661         |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |      0.0319 |      -0.0067 |       0.0717 | 101/87                       | 0.3431         | 107/81                       | 0.0680         | 108/79                       | 0.0403         |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |      0.0656 |       0.0334 |       0.1006 | 98/52                        | 0.0002         | 95/51                        | 0.0003         | 102/50                       | <0.0001        |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |      0.0573 |       0.0209 |       0.095  | 110/78                       | 0.0235         | 114/61                       | <0.0001        | 109/70                       | 0.0044         |