# Results on the `test` split (746 runs, 307 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 26.2% [24.9%, 27.6%] |           |  0.702 |     0.599 | 0.506 |
| First step                | heuristic           | 5.5% [3.4%, 7.7%]    |           |  0.547 |     0.319 | 0.357 |
| Last step                 | heuristic           | 48.0% [44.0%, 52.3%] |           |  0.787 |     0.665 | 0.649 |
| First tool error          | heuristic           | 39.9% [35.8%, 44.4%] |           |  0.678 |     0.672 | 0.585 |
| Positional prior          | heuristic           | 47.8% [43.8%, 52.0%] |           |  0.697 |     0.666 | 0.627 |
| Logistic regression       | per-step features   | 53.9% [50.0%, 58.1%] |           |  0.842 |     0.725 | 0.703 |
| LightGBM LambdaRank       | per-step features   | 74.1% [70.6%, 78.2%] |           |  0.936 |     0.886 | 0.841 |
| TF-IDF step text (LR)     | per-step text       | 90.3% [87.3%, 93.1%] |           |  0.981 |     0.93  | 0.943 |
| Per-step MLP (no context) | per-step embeddings | 79.4% [75.8%, 82.9%] |     0.006 |  0.952 |     0.888 | 0.876 |
| Hierarchical transformer  | whole-run context   | 73.1% [69.7%, 76.6%] |     0.016 |  0.926 |     0.865 | 0.834 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.0626 |      -0.0865 |      -0.0389 | 44/81                        | 0.0012         | 37/96                        | <0.0001        | 40/84                        | <0.0001        |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |     -0.0098 |      -0.0465 |       0.0265 | 89/90                        | 1.0000         | 74/95                        | 0.1237         | 83/83                        | 1.0000         |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.2024 |       0.16   |       0.2454 |                              |                |                              |                |                              |                | 194/43                    | <0.0001     |
| Logistic regression vs TF-IDF step text (LR)          |     -0.3646 |      -0.4085 |      -0.3164 |                              |                |                              |                |                              |                | 10/282                    | <0.0001     |
| Hierarchical transformer vs TF-IDF step text (LR)     |     -0.172  |      -0.2004 |      -0.1375 | 23/145                       | <0.0001        | 24/166                       | <0.0001        | 24/145                       | <0.0001        |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |     -0.1095 |      -0.1379 |      -0.081  | 18/103                       | <0.0001        | 22/105                       | <0.0001        | 23/100                       | <0.0001        |                           |             |

## Top-1 by framework

| framework   |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| alfagent    |     34 |         0.033 |              0     |                 0.029 |                 0.765 |                   1     |                       0.863 |                      0.735 |
| dylan       |     20 |         0.094 |              0     |                 0.1   |                 0.55  |                   0.7   |                       0.483 |                      0.483 |
| macnet      |     37 |         0.378 |              0     |                 0.514 |                 0.865 |                   0.838 |                       0.667 |                      0.739 |
| mathchat    |     94 |         0.237 |              0.809 |                 0.819 |                 0.968 |                   0.947 |                       0.876 |                      0.812 |
| metagpt     |     13 |         0.333 |              0     |                 0.692 |                 0.692 |                   0.538 |                       0.692 |                      0.667 |
| smolagents  |    548 |         0.276 |              0.512 |                 0.536 |                 0.701 |                   0.911 |                       0.798 |                      0.727 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |    516 |              0.641 |                 0.7   |                 0.843 |                   0.952 |                       0.889 |                      0.844 |
| 6-10  |    159 |              0.151 |                 0.22  |                 0.491 |                   0.786 |                       0.553 |                      0.447 |
| 11-20 |     37 |              0.041 |                 0.135 |                 0.378 |                   0.649 |                       0.441 |                      0.387 |
| 21-40 |     34 |              0     |                 0.029 |                 0.765 |                   1     |                       0.863 |                      0.735 |
| 41+   |      0 |            nan     |               nan     |               nan     |                 nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     391 |             0.312 |             0.992 |
| Logistic regression       |     344 |             0.346 |             0.855 |
| LightGBM LambdaRank       |     193 |             0.29  |             0.58  |
| TF-IDF step text (LR)     |      72 |             0.181 |             0.778 |
| Per-step MLP (no context) |     157 |             0.261 |             0.516 |
| Hierarchical transformer  |     194 |             0.227 |             0.464 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9800810830276092,
 "auroc_same_kind(action)": 0.9863783291600273,
 "auroc_by_framework": {
  "alfagent": 1.0,
  "dylan": 0.858,
  "macnet": 0.926,
  "mathchat": 0.997,
  "metagpt": 0.719,
  "smolagents": 0.976
 }
}
```
Terms most indicative of an injected step: thought ll, that, df, boxed, thought to, thought since, since, ll, the, since the, confident, yields, before, code web_search, am confident, final_answer, placement, already, that the, so

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:---------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 74.1% [70.8%, 77.7%] |     0.023 |  0.937 |     0.873 | 0.844 |
| Masked transformer, short text                           | fair comparison | 77.0% [73.3%, 80.4%] |     0.002 |  0.941 |     0.875 | 0.86  |
| MLP, short text                                          | fair comparison | 78.9% [75.1%, 82.5%] |     0.016 |  0.945 |     0.885 | 0.871 |
| Full transformer, long text                              | fair comparison | 76.1% [72.9%, 79.4%] |     0.019 |  0.937 |     0.866 | 0.853 |
| Masked transformer, long text                            | fair comparison | 78.1% [74.7%, 81.3%] |     0.014 |  0.942 |     0.864 | 0.864 |
| MLP, long text                                           | fair comparison | 80.8% [77.0%, 84.5%] |     0.005 |  0.953 |     0.886 | 0.882 |
| Full transformer, style-normalized                       | fair comparison | 77.3% [74.0%, 80.7%] |     0.014 |  0.939 |     0.87  | 0.861 |
| Masked transformer, style-normalized                     | fair comparison | 78.4% [74.5%, 82.0%] |     0.006 |  0.937 |     0.875 | 0.867 |
| MLP, style-normalized                                    | fair comparison | 81.5% [77.9%, 85.1%] |     0.005 |  0.946 |     0.895 | 0.885 |
| Full transformer, long text, no length/position          | fair comparison | 78.0% [73.9%, 81.9%] |     0.017 |  0.928 |     0.866 | 0.861 |
| Masked transformer, long text, no length/position        | fair comparison | 77.8% [73.8%, 81.9%] |     0.01  |  0.928 |     0.864 | 0.86  |
| MLP, long text, no length/position                       | fair comparison | 77.6% [73.8%, 81.4%] |     0.006 |  0.933 |     0.862 | 0.861 |
| Full transformer, style-normalized, no length/position   | fair comparison | 79.3% [75.5%, 82.8%] |     0.01  |  0.933 |     0.865 | 0.87  |
| Masked transformer, style-normalized, no length/position | fair comparison | 80.7% [77.1%, 84.4%] |     0.009 |  0.939 |     0.878 | 0.879 |
| MLP, style-normalized, no length/position                | fair comparison | 81.0% [77.2%, 84.8%] |     0.005 |  0.945 |     0.878 | 0.882 |
| TF-IDF, short text                                       | fair comparison | 89.1% [86.0%, 91.9%] |           |  0.977 |     0.923 | 0.935 |
| TF-IDF, long text                                        | fair comparison | 90.3% [87.3%, 93.2%] |           |  0.98  |     0.928 | 0.942 |
| TF-IDF, style-normalized                                 | fair comparison | 87.4% [84.0%, 90.5%] |           |  0.971 |     0.912 | 0.922 |
| LightGBM (fair comparison)                               | fair comparison | 71.7% [68.0%, 75.6%] |           |  0.936 |     0.877 | 0.827 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|
| Full transformer, short text vs Masked transformer, short text                                                     |     -0.029  |      -0.0491 |      -0.0099 | 41/59                        | 0.0886         | 37/78                        | 0.0002         | 45/51                        | 0.6101         |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0478 |      -0.0725 |      -0.0266 | 34/78                        | <0.0001        | 40/84                        | <0.0001        | 38/57                        | 0.0642         |
| Full transformer, long text vs Masked transformer, long text                                                       |     -0.0201 |      -0.0376 |      -0.0013 | 32/71                        | 0.0002         | 49/41                        | 0.4608         | 44/58                        | 0.1978         |
| Full transformer, long text vs MLP, long text                                                                      |     -0.0478 |      -0.0691 |      -0.0262 | 25/73                        | <0.0001        | 33/49                        | 0.0970         | 28/71                        | <0.0001        |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |     -0.0116 |      -0.0287 |       0.0053 | 43/53                        | 0.3584         | 35/57                        | 0.0280         | 51/45                        | 0.6101         |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.0424 |      -0.061  |      -0.0231 | 31/66                        | 0.0005         | 29/73                        | <0.0001        | 35/51                        | 0.1052         |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |      0.0013 |      -0.0158 |       0.0182 | 40/27                        | 0.1421         | 21/43                        | 0.0081         | 43/31                        | 0.2007         |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |      0.004  |      -0.0122 |       0.0211 | 42/27                        | 0.0912         | 24/41                        | 0.0464         | 34/23                        | 0.1849         |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |     -0.0147 |      -0.0277 |      -0.0008 | 14/34                        | 0.0055         | 34/30                        | 0.7080         | 12/29                        | 0.0115         |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |     -0.0174 |      -0.0325 |      -0.0018 | 20/43                        | 0.0052         | 22/29                        | 0.4011         | 22/31                        | 0.2717         |
| Full transformer, short text vs TF-IDF, short text                                                                 |     -0.1492 |      -0.1769 |      -0.1199 | 25/130                       | <0.0001        | 22/151                       | <0.0001        | 25/121                       | <0.0001        |
| MLP, short text vs TF-IDF, short text                                                                              |     -0.1014 |      -0.129  |      -0.0711 | 26/87                        | <0.0001        | 24/109                       | <0.0001        | 23/100                       | <0.0001        |
| Full transformer, long text vs TF-IDF, long text                                                                   |     -0.143  |      -0.1729 |      -0.1108 | 18/137                       | <0.0001        | 21/112                       | <0.0001        | 13/123                       | <0.0001        |
| MLP, long text vs TF-IDF, long text                                                                                |     -0.0952 |      -0.127  |      -0.0611 | 24/95                        | <0.0001        | 22/97                        | <0.0001        | 26/93                        | <0.0001        |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |     -0.1014 |      -0.1282 |      -0.0736 | 24/103                       | <0.0001        | 27/111                       | <0.0001        | 28/92                        | <0.0001        |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.059  |      -0.0839 |      -0.0334 | 25/69                        | <0.0001        | 31/71                        | <0.0001        | 28/76                        | <0.0001        |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |      0.0241 |      -0.0131 |       0.0596 | 106/83                       | 0.1093         | 95/96                        | 1.0000         | 104/72                       | 0.0192         |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |      0.0433 |       0.0087 |       0.0751 | 91/71                        | 0.1352         | 106/58                       | 0.0002         | 96/67                        | 0.0280         |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |      0.0554 |       0.0169 |       0.0902 | 102/64                       | 0.0039         | 103/70                       | 0.0147         | 120/67                       | 0.0001         |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |      0.0626 |       0.0295 |       0.0986 | 109/53                       | <0.0001        | 97/65                        | 0.0146         | 107/55                       | <0.0001        |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |      0.0755 |       0.0333 |       0.1134 | 110/61                       | 0.0002         | 118/54                       | <0.0001        | 114/58                       | <0.0001        |