# Results on the `test` split (746 runs, 307 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 26.2% [24.9%, 27.6%] |           |  0.702 |     0.599 | 0.506 |
| First step                | heuristic           | 5.5% [3.4%, 7.7%]    |           |  0.547 |     0.319 | 0.357 |
| Last step                 | heuristic           | 48.0% [44.0%, 52.3%] |           |  0.787 |     0.665 | 0.649 |
| First tool error          | heuristic           | 39.9% [35.8%, 44.4%] |           |  0.678 |     0.672 | 0.585 |
| Positional prior          | heuristic           | 47.8% [43.8%, 52.0%] |           |  0.697 |     0.666 | 0.627 |
| Logistic regression       | per-step features   | 54.6% [51.0%, 58.6%] |           |  0.849 |     0.739 | 0.709 |
| LightGBM LambdaRank       | per-step features   | 74.5% [70.9%, 78.5%] |           |  0.944 |     0.897 | 0.844 |
| TF-IDF step text (LR)     | per-step text       | 90.8% [87.9%, 93.4%] |           |  0.984 |     0.932 | 0.945 |
| Per-step MLP (no context) | per-step embeddings | 80.1% [76.2%, 83.8%] |     0.007 |  0.947 |     0.897 | 0.877 |
| Hierarchical transformer  | whole-run context   | 72.1% [68.6%, 75.5%] |     0.017 |  0.928 |     0.854 | 0.83  |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.08   |      -0.1108 |      -0.0497 | 47/116                       | <0.0001        | 42/98                        | <0.0001        | 50/104                       | <0.0001        |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |     -0.0246 |      -0.0644 |       0.0137 | 80/113                       | 0.0210         | 81/95                        | 0.3271         | 93/101                       | 0.6154         |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.1997 |       0.1597 |       0.2411 |                              |                |                              |                |                              |                | 189/40                    | <0.0001     |
| Logistic regression vs TF-IDF step text (LR)          |     -0.3619 |      -0.4069 |      -0.313  |                              |                |                              |                |                              |                | 13/283                    | <0.0001     |
| Hierarchical transformer vs TF-IDF step text (LR)     |     -0.1868 |      -0.2196 |      -0.1533 | 14/168                       | <0.0001        | 16/151                       | <0.0001        | 21/150                       | <0.0001        |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |     -0.1068 |      -0.1377 |      -0.0782 | 22/107                       | <0.0001        | 18/97                        | <0.0001        | 19/94                        | <0.0001        |                           |             |

## Top-1 by framework

| framework   |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| alfagent    |     34 |         0.033 |              0     |                 0     |                 0.853 |                   1     |                       0.824 |                      0.637 |
| dylan       |     20 |         0.094 |              0     |                 0.15  |                 0.4   |                   0.75  |                       0.483 |                      0.5   |
| macnet      |     37 |         0.378 |              0     |                 0.405 |                 0.865 |                   0.838 |                       0.721 |                      0.703 |
| mathchat    |     94 |         0.237 |              0.809 |                 0.819 |                 0.989 |                   0.947 |                       0.904 |                      0.798 |
| metagpt     |     13 |         0.333 |              0     |                 0.692 |                 0.692 |                   0.538 |                       0.692 |                      0.692 |
| smolagents  |    548 |         0.276 |              0.512 |                 0.553 |                 0.703 |                   0.914 |                       0.801 |                      0.723 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |    516 |              0.641 |                 0.698 |                 0.839 |                   0.953 |                       0.907 |                      0.829 |
| 6-10  |    159 |              0.151 |                 0.258 |                 0.516 |                   0.792 |                       0.547 |                      0.451 |
| 11-20 |     37 |              0.041 |                 0.162 |                 0.324 |                   0.676 |                       0.387 |                      0.45  |
| 21-40 |     34 |              0     |                 0     |                 0.853 |                   1     |                       0.824 |                      0.637 |
| 41+   |      0 |            nan     |               nan     |               nan     |                 nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     391 |             0.312 |             0.992 |
| Logistic regression       |     339 |             0.339 |             0.82  |
| LightGBM LambdaRank       |     190 |             0.289 |             0.584 |
| TF-IDF step text (LR)     |      69 |             0.159 |             0.797 |
| Per-step MLP (no context) |     154 |             0.182 |             0.37  |
| Hierarchical transformer  |     223 |             0.215 |             0.48  |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9805444461102488,
 "auroc_same_kind(action)": 0.9866071780863495,
 "auroc_by_framework": {
  "alfagent": 1.0,
  "dylan": 0.888,
  "macnet": 0.93,
  "mathchat": 0.997,
  "metagpt": 0.743,
  "smolagents": 0.976
 }
}
```
Terms most indicative of an injected step: thought ll, boxed, thought to, that, df, thought since, since, ll, since the, the, yields, final_answer, based on, code web_search, based, before, already, placement, keeps, it

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:---------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 72.5% [69.3%, 75.7%] |     0.058 |  0.934 |     0.857 | 0.834 |
| Masked transformer, short text                           | fair comparison | 76.4% [73.0%, 80.0%] |     0.015 |  0.944 |     0.874 | 0.857 |
| MLP, short text                                          | fair comparison | 79.3% [75.9%, 82.6%] |     0.017 |  0.945 |     0.896 | 0.873 |
| Full transformer, long text                              | fair comparison | 77.2% [73.9%, 80.6%] |     0.009 |  0.942 |     0.874 | 0.859 |
| Masked transformer, long text                            | fair comparison | 76.5% [72.8%, 80.4%] |     0.004 |  0.933 |     0.866 | 0.854 |
| MLP, long text                                           | fair comparison | 80.7% [76.9%, 84.2%] |     0.009 |  0.949 |     0.89  | 0.881 |
| Full transformer, style-normalized                       | fair comparison | 75.9% [72.5%, 79.1%] |     0.031 |  0.934 |     0.865 | 0.85  |
| Masked transformer, style-normalized                     | fair comparison | 76.5% [73.2%, 79.8%] |     0.022 |  0.93  |     0.861 | 0.854 |
| MLP, style-normalized                                    | fair comparison | 82.2% [78.8%, 85.6%] |     0.012 |  0.951 |     0.896 | 0.89  |
| Full transformer, long text, no length/position          | fair comparison | 78.2% [74.8%, 82.0%] |     0.015 |  0.932 |     0.861 | 0.863 |
| Masked transformer, long text, no length/position        | fair comparison | 76.0% [72.0%, 80.2%] |     0.005 |  0.924 |     0.861 | 0.85  |
| MLP, long text, no length/position                       | fair comparison | 77.4% [73.5%, 81.3%] |     0.008 |  0.932 |     0.864 | 0.86  |
| Full transformer, style-normalized, no length/position   | fair comparison | 79.7% [75.9%, 83.4%] |     0.014 |  0.937 |     0.87  | 0.873 |
| Masked transformer, style-normalized, no length/position | fair comparison | 79.0% [75.3%, 82.9%] |     0.008 |  0.935 |     0.874 | 0.868 |
| MLP, style-normalized, no length/position                | fair comparison | 80.9% [77.1%, 84.7%] |     0.008 |  0.943 |     0.885 | 0.88  |
| TF-IDF, short text                                       | fair comparison | 89.6% [86.6%, 92.4%] |           |  0.977 |     0.925 | 0.938 |
| TF-IDF, long text                                        | fair comparison | 91.0% [88.1%, 93.8%] |           |  0.981 |     0.93  | 0.946 |
| TF-IDF, style-normalized                                 | fair comparison | 86.5% [83.0%, 89.8%] |           |  0.968 |     0.906 | 0.916 |
| LightGBM (fair comparison)                               | fair comparison | 73.1% [69.1%, 76.9%] |           |  0.94  |     0.886 | 0.835 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|
| Full transformer, short text vs Masked transformer, short text                                                     |     -0.0384 |      -0.0609 |      -0.0159 | 34/120                       | <0.0001        | 55/47                        | 0.4884         | 49/57                        | 0.4968         |
| Full transformer, short text vs MLP, short text                                                                    |     -0.0679 |      -0.0929 |      -0.0455 | 31/146                       | <0.0001        | 52/68                        | 0.1706         | 52/73                        | 0.0732         |
| Full transformer, long text vs Masked transformer, long text                                                       |      0.0076 |      -0.0101 |       0.0244 | 47/45                        | 0.9170         | 43/32                        | 0.2480         | 47/43                        | 0.7520         |
| Full transformer, long text vs MLP, long text                                                                      |     -0.0349 |      -0.0555 |      -0.0145 | 31/58                        | 0.0055         | 34/60                        | 0.0095         | 33/58                        | 0.0115         |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |     -0.0063 |      -0.0238 |       0.0125 | 38/83                        | <0.0001        | 44/30                        | 0.1302         | 55/38                        | 0.0966         |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.0634 |      -0.085  |      -0.0425 | 27/110                       | <0.0001        | 29/51                        | 0.0183         | 30/67                        | 0.0002         |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |      0.0223 |       0.0066 |       0.0377 | 57/31                        | 0.0073         | 43/25                        | 0.0385         | 28/22                        | 0.4799         |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |      0.008  |      -0.0065 |       0.0233 | 45/25                        | 0.0225         | 35/38                        | 0.8151         | 31/30                        | 1.0000         |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |      0.0063 |      -0.0078 |       0.0202 | 32/24                        | 0.3497         | 22/22                        | 1.0000         | 26/20                        | 0.4614         |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |     -0.0121 |      -0.0285 |       0.0026 | 25/30                        | 0.5901         | 15/37                        | 0.0032         | 30/30                        | 1.0000         |
| Full transformer, short text vs TF-IDF, short text                                                                 |     -0.1707 |      -0.202  |      -0.1403 | 20/196                       | <0.0001        | 20/122                       | <0.0001        | 19/119                       | <0.0001        |
| MLP, short text vs TF-IDF, short text                                                                              |     -0.1028 |      -0.132  |      -0.0736 | 30/91                        | <0.0001        | 27/113                       | <0.0001        | 29/108                       | <0.0001        |
| Full transformer, long text vs TF-IDF, long text                                                                   |     -0.1381 |      -0.1656 |      -0.1103 | 17/127                       | <0.0001        | 21/117                       | <0.0001        | 15/118                       | <0.0001        |
| MLP, long text vs TF-IDF, long text                                                                                |     -0.1032 |      -0.134  |      -0.072  | 21/104                       | <0.0001        | 25/95                        | <0.0001        | 19/97                        | <0.0001        |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |     -0.1059 |      -0.1326 |      -0.0772 | 20/124                       | <0.0001        | 22/80                        | <0.0001        | 24/99                        | <0.0001        |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.0424 |      -0.0654 |      -0.0154 | 35/56                        | 0.0354         | 26/62                        | 0.0002         | 32/70                        | 0.0002         |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |     -0.0054 |      -0.0447 |       0.0295 | 65/119                       | <0.0001        | 104/84                       | 0.1657         | 103/81                       | 0.1214         |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |      0.0416 |       0.0072 |       0.076  | 101/77                       | 0.0844         | 103/65                       | 0.0042         | 101/70                       | 0.0215         |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |      0.0282 |      -0.0097 |       0.0649 | 89/93                        | 0.8241         | 108/66                       | 0.0018         | 103/78                       | 0.0741         |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |      0.0518 |       0.0131 |       0.0926 | 113/62                       | 0.0001         | 105/69                       | 0.0078         | 97/68                        | 0.0290         |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |      0.0661 |       0.024  |       0.108  | 118/60                       | <0.0001        | 104/66                       | 0.0044         | 118/66                       | 0.0002         |