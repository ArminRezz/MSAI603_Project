# Results on the `heldout_fw` split (1052 runs, 414 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 20.9% [20.1%, 21.8%] |           |  0.624 |     0.486 | 0.451 |
| First step                | heuristic           | 12.6% [10.3%, 14.9%] |           |  0.721 |     0.26  | 0.392 |
| Last step                 | heuristic           | 43.2% [39.7%, 46.6%] |           |  0.564 |     0.516 | 0.572 |
| First tool error          | heuristic           | 41.1% [37.5%, 44.5%] |           |  0.58  |     0.526 | 0.56  |
| Positional prior          | heuristic           | 42.8% [39.3%, 46.5%] |           |  0.634 |     0.519 | 0.585 |
| Logistic regression       | per-step features   | 37.0% [33.5%, 40.6%] |           |  0.536 |     0.491 | 0.525 |
| LightGBM LambdaRank       | per-step features   | 39.9% [36.7%, 42.8%] |           |  0.794 |     0.556 | 0.619 |
| TF-IDF step text (LR)     | per-step text       | 51.6% [48.3%, 54.8%] |           |  0.826 |     0.7   | 0.681 |
| Per-step MLP (no context) | per-step embeddings | 24.6% [22.5%, 26.7%] |     0.143 |  0.62  |     0.428 | 0.469 |
| Hierarchical transformer  | whole-run context   | 43.2% [40.0%, 46.6%] |     0.017 |  0.682 |     0.636 | 0.596 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   | only_first/second_right   | mcnemar_p   |
|:------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|:--------------------------|:------------|
| Hierarchical transformer vs Per-step MLP (no context) |      0.1863 |       0.1632 |       0.2138 | 192/117                      | <0.0001        | 430/89                       | <0.0001        | 255/83                       | <0.0001        |                           |             |
| Hierarchical transformer vs LightGBM LambdaRank       |      0.0326 |      -0.0061 |       0.0759 | 245/203                      | 0.0526         | 217/203                      | 0.5259         | 245/198                      | 0.0287         |                           |             |
| LightGBM LambdaRank vs Logistic regression            |      0.0295 |      -0.0125 |       0.0699 |                              |                |                              |                |                              |                | 212/181                   | 0.1301      |
| Logistic regression vs TF-IDF step text (LR)          |     -0.1464 |      -0.1959 |      -0.0979 |                              |                |                              |                |                              |                | 168/322                   | <0.0001     |
| Hierarchical transformer vs TF-IDF step text (LR)     |     -0.0843 |      -0.1272 |      -0.041  | 201/282                      | 0.0003         | 172/281                      | <0.0001        | 199/275                      | 0.0006         |                           |             |
| Per-step MLP (no context) vs TF-IDF step text (LR)    |     -0.2706 |      -0.309  |      -0.233  | 165/321                      | <0.0001        | 53/503                       | <0.0001        | 134/382                      | <0.0001        |                           |             |

## Top-1 by framework

| framework    |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:-------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| debate       |    241 |         0.167 |              0     |                  0    |                 0.349 |                   0.685 |                       0.077 |                      0.266 |
| magentic-one |    811 |         0.222 |              0.556 |                  0.48 |                 0.414 |                   0.466 |                       0.296 |                      0.481 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF step text (LR) |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|------------------------:|----------------------------:|---------------------------:|
| 1-5   |    482 |              0.797 |                 0.753 |                 0.492 |                   0.554 |                       0.402 |                      0.737 |
| 6-10  |    447 |              0.103 |                 0.051 |                 0.347 |                   0.535 |                       0.128 |                      0.197 |
| 11-20 |    116 |              0.177 |                 0.026 |                 0.233 |                   0.302 |                       0.066 |                      0.095 |
| 21-40 |      7 |              0.036 |                 0     |                 0.143 |                   0.286 |                       0     |                      0.048 |
| 41+   |      0 |            nan     |               nan     |               nan     |                 nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     605 |             0.127 |             0.959 |
| Logistic regression       |     663 |             0.124 |             0.81  |
| LightGBM LambdaRank       |     632 |             0.133 |             0.391 |
| TF-IDF step text (LR)     |     509 |             0.108 |             0.395 |
| Per-step MLP (no context) |     665 |             0.135 |             0.364 |
| Hierarchical transformer  |     590 |             0.176 |             0.466 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.7065763236260423,
 "auroc_same_kind(agent)": 0.69013259414196,
 "auroc_by_framework": {
  "debate": 0.756,
  "magentic-one": 0.69
 }
}
```
Terms most indicative of an injected step: thought ll, boxed, thought to, that, df, thought since, since, ll, since the, the, yields, final_answer, based on, code web_search, based, before, already, placement, keeps, it

## Fair comparison (fit on 85% of train; not comparable with the main table)

| model                                                    | family          | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:---------------------------------------------------------|:----------------|:---------------------|----------:|-------:|----------:|------:|
| Full transformer, short text                             | fair comparison | 26.8% [24.6%, 29.0%] |     0.127 |  0.631 |     0.588 | 0.483 |
| Masked transformer, short text                           | fair comparison | 34.6% [31.6%, 37.6%] |     0.04  |  0.61  |     0.512 | 0.53  |
| MLP, short text                                          | fair comparison | 31.9% [29.7%, 34.3%] |     0.164 |  0.651 |     0.477 | 0.517 |
| Full transformer, long text                              | fair comparison | 28.2% [26.1%, 30.3%] |     0.06  |  0.672 |     0.609 | 0.507 |
| Masked transformer, long text                            | fair comparison | 36.5% [33.8%, 39.3%] |     0.057 |  0.659 |     0.558 | 0.556 |
| MLP, long text                                           | fair comparison | 35.9% [33.4%, 38.6%] |     0.081 |  0.688 |     0.569 | 0.554 |
| Full transformer, style-normalized                       | fair comparison | 25.5% [23.5%, 27.4%] |     0.108 |  0.629 |     0.604 | 0.487 |
| Masked transformer, style-normalized                     | fair comparison | 26.7% [24.2%, 29.4%] |     0.078 |  0.592 |     0.487 | 0.48  |
| MLP, style-normalized                                    | fair comparison | 26.1% [24.3%, 27.8%] |     0.159 |  0.659 |     0.553 | 0.49  |
| Full transformer, long text, no length/position          | fair comparison | 46.1% [42.8%, 49.3%] |     0.026 |  0.75  |     0.583 | 0.633 |
| Masked transformer, long text, no length/position        | fair comparison | 37.0% [34.2%, 39.8%] |     0.049 |  0.734 |     0.539 | 0.577 |
| MLP, long text, no length/position                       | fair comparison | 45.4% [42.2%, 48.5%] |     0.008 |  0.731 |     0.585 | 0.625 |
| Full transformer, style-normalized, no length/position   | fair comparison | 33.0% [30.3%, 35.9%] |     0.054 |  0.709 |     0.467 | 0.551 |
| Masked transformer, style-normalized, no length/position | fair comparison | 26.4% [24.2%, 28.7%] |     0.064 |  0.675 |     0.464 | 0.501 |
| MLP, style-normalized, no length/position                | fair comparison | 33.0% [30.1%, 36.1%] |     0.02  |  0.696 |     0.495 | 0.545 |
| TF-IDF, short text                                       | fair comparison | 40.0% [36.9%, 43.2%] |           |  0.779 |     0.612 | 0.6   |
| TF-IDF, long text                                        | fair comparison | 51.2% [48.1%, 54.5%] |           |  0.825 |     0.69  | 0.677 |
| TF-IDF, style-normalized                                 | fair comparison | 54.1% [50.6%, 57.3%] |           |  0.815 |     0.696 | 0.695 |
| LightGBM (fair comparison)                               | fair comparison | 36.1% [32.8%, 39.2%] |           |  0.775 |     0.539 | 0.592 |

### Paired comparisons

| comparison                                                                                                         |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right_s0   | mcnemar_p_s0   | only_first/second_right_s1   | mcnemar_p_s1   | only_first/second_right_s2   | mcnemar_p_s2   |
|:-------------------------------------------------------------------------------------------------------------------|------------:|-------------:|-------------:|:-----------------------------|:---------------|:-----------------------------|:---------------|:-----------------------------|:---------------|
| Full transformer, short text vs Masked transformer, short text                                                     |     -0.0779 |      -0.104  |      -0.0519 | 85/289                       | <0.0001        | 114/129                      | 0.3692         | 125/152                      | 0.1181         |
| Full transformer, short text vs MLP, short text                                                                    |     -0.051  |      -0.0703 |      -0.0301 | 73/399                       | <0.0001        | 296/104                      | <0.0001        | 107/134                      | 0.0938         |
| Full transformer, long text vs Masked transformer, long text                                                       |     -0.0827 |      -0.1074 |      -0.0586 | 87/172                       | <0.0001        | 124/200                      | <0.0001        | 115/215                      | <0.0001        |
| Full transformer, long text vs MLP, long text                                                                      |     -0.077  |      -0.1017 |      -0.0538 | 62/294                       | <0.0001        | 211/145                      | 0.0006         | 91/168                       | <0.0001        |
| Full transformer, style-normalized vs Masked transformer, style-normalized                                         |     -0.0124 |      -0.0379 |       0.0116 | 101/175                      | <0.0001        | 186/157                      | 0.1304         | 93/87                        | 0.7095         |
| Full transformer, style-normalized vs MLP, style-normalized                                                        |     -0.006  |      -0.0258 |       0.0145 | 94/406                       | <0.0001        | 216/98                       | <0.0001        | 278/103                      | <0.0001        |
| Full transformer, long text, no length/position vs Masked transformer, long text, no length/position               |      0.0903 |       0.0682 |       0.1112 | 187/76                       | <0.0001        | 182/72                       | <0.0001        | 131/67                       | <0.0001        |
| Full transformer, long text, no length/position vs MLP, long text, no length/position                              |      0.0063 |      -0.0091 |       0.0229 | 82/103                       | 0.1412         | 84/66                        | 0.1649         | 81/58                        | 0.0616         |
| Full transformer, style-normalized, no length/position vs Masked transformer, style-normalized, no length/position |      0.0665 |       0.0421 |       0.0904 | 258/110                      | <0.0001        | 95/74                        | 0.1237         | 166/125                      | 0.0189         |
| Full transformer, style-normalized, no length/position vs MLP, style-normalized, no length/position                |      0.0006 |      -0.0173 |       0.0174 | 127/88                       | 0.0094         | 81/165                       | <0.0001        | 114/67                       | 0.0006         |
| Full transformer, short text vs TF-IDF, short text                                                                 |     -0.1318 |      -0.169  |      -0.0951 | 80/370                       | <0.0001        | 192/283                      | <0.0001        | 213/248                      | 0.1132         |
| MLP, short text vs TF-IDF, short text                                                                              |     -0.0808 |      -0.1199 |      -0.0413 | 244/208                      | 0.0996         | 88/371                       | <0.0001        | 230/238                      | 0.7463         |
| Full transformer, long text vs TF-IDF, long text                                                                   |     -0.23   |      -0.2649 |      -0.1946 | 108/414                      | <0.0001        | 146/325                      | <0.0001        | 122/363                      | <0.0001        |
| MLP, long text vs TF-IDF, long text                                                                                |     -0.153  |      -0.1935 |      -0.1103 | 197/271                      | 0.0007         | 134/379                      | <0.0001        | 158/322                      | <0.0001        |
| Full transformer, style-normalized vs TF-IDF, style-normalized                                                     |     -0.2861 |      -0.3213 |      -0.2528 | 66/481                       | <0.0001        | 95/393                       | <0.0001        | 98/285                       | <0.0001        |
| MLP, style-normalized vs TF-IDF, style-normalized                                                                  |     -0.2801 |      -0.314  |      -0.2452 | 138/241                      | <0.0001        | 75/491                       | <0.0001        | 82/444                       | <0.0001        |
| Full transformer, short text vs LightGBM (fair comparison)                                                         |     -0.0928 |      -0.1289 |      -0.0572 | 73/322                       | <0.0001        | 197/247                      | 0.0199         | 201/195                      | 0.8017         |
| Full transformer, long text vs LightGBM (fair comparison)                                                          |     -0.0789 |      -0.1141 |      -0.044  | 130/277                      | <0.0001        | 181/201                      | 0.3310         | 164/246                      | <0.0001        |
| Full transformer, style-normalized vs LightGBM (fair comparison)                                                   |     -0.1065 |      -0.1411 |      -0.0716 | 96/323                       | <0.0001        | 167/277                      | <0.0001        | 213/212                      | 1.0000         |
| Full transformer, long text, no length/position vs LightGBM (fair comparison)                                      |      0.0995 |       0.0585 |       0.1364 | 234/159                      | 0.0002         | 254/145                      | <0.0001        | 259/129                      | <0.0001        |
| Full transformer, style-normalized, no length/position vs LightGBM (fair comparison)                               |     -0.0311 |      -0.0674 |       0.0046 | 200/214                      | 0.5229         | 157/253                      | <0.0001        | 227/215                      | 0.6009         |