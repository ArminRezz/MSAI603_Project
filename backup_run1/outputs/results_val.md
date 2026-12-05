# Results on the `val` split (489 runs, 223 task groups)

| model                     | family              | top-1 [95% CI]       |   seed sd |   top3 |   within1 |   mrr |
|:--------------------------|:--------------------|:---------------------|----------:|-------:|----------:|------:|
| Random step               | heuristic           | 20.7% [19.5%, 21.8%] |           |  0.62  |     0.511 | 0.445 |
| First step                | heuristic           | 2.0% [0.9%, 3.2%]    |           |  0.456 |     0.027 | 0.275 |
| Last step                 | heuristic           | 35.6% [31.3%, 40.6%] |           |  0.781 |     0.679 | 0.582 |
| First tool error          | heuristic           | 37.6% [33.4%, 42.8%] |           |  0.759 |     0.757 | 0.589 |
| Positional prior          | heuristic           | 35.7% [31.4%, 40.7%] |           |  0.771 |     0.68  | 0.579 |
| Logistic regression       | per-step features   | 49.7% [44.6%, 54.5%] |           |  0.814 |     0.785 | 0.67  |
| LightGBM LambdaRank       | per-step features   | 71.0% [66.4%, 76.1%] |           |  0.926 |     0.881 | 0.819 |
| TF-IDF step text (LR)     | per-step text       | 85.1% [80.2%, 90.9%] |           |  0.924 |     0.888 | 0.897 |
| Per-step MLP (no context) | per-step embeddings | 82.6% [78.8%, 87.1%] |     0.005 |  0.928 |     0.897 | 0.884 |
| Hierarchical transformer  | whole-run context   | 77.7% [73.5%, 82.2%] |     0.011 |  0.907 |     0.872 | 0.853 |

## Paired comparisons (same runs)

| comparison                                            |   diff_top1 |   diff_ci_lo |   diff_ci_hi |   only_first_right |   only_second_right |   mcnemar_p |
|:------------------------------------------------------|------------:|-------------:|-------------:|-------------------:|--------------------:|------------:|
| Hierarchical transformer vs Per-step MLP (no context) |     -0.0491 |      -0.0725 |      -0.0261 |                 20 |                  36 |      0.044  |
| Hierarchical transformer vs LightGBM LambdaRank       |      0.0675 |       0.0317 |       0.1061 |                 69 |                  30 |      0.0001 |
| LightGBM LambdaRank vs Logistic regression            |      0.2127 |       0.1618 |       0.2628 |                118 |                  14 |      0      |
| Logistic regression vs TF-IDF step text (LR)          |     -0.3538 |      -0.4109 |      -0.2933 |                 22 |                 195 |      0      |

## Top-1 by framework

| framework   |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   Per-step MLP (no context) |   Hierarchical transformer |
|:------------|-------:|-------------------:|----------------------:|----------------------:|----------------------------:|---------------------------:|
| alfagent    |     42 |               0    |                 0     |                 0.643 |                       0.849 |                      0.849 |
| smolagents  |    447 |               0.39 |                 0.544 |                 0.716 |                       0.824 |                      0.77  |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   Per-step MLP (no context) |   Hierarchical transformer |
|:------|-------:|-------------------:|----------------------:|----------------------:|----------------------------:|---------------------------:|
| 1-5   |    295 |              0.58  |                 0.681 |                 0.861 |                       0.963 |                      0.931 |
| 6-10  |    136 |              0.022 |                 0.309 |                 0.478 |                       0.586 |                      0.483 |
| 11-20 |     16 |              0.031 |                 0     |                 0.062 |                       0.292 |                      0.25  |
| 21-40 |     42 |              0     |                 0     |                 0.643 |                       0.849 |                      0.849 |
| 41+   |      0 |            nan     |               nan     |               nan     |                     nan     |                    nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                           |   wrong |   one_after_label |   any_after_label |
|:--------------------------|--------:|------------------:|------------------:|
| Positional prior          |     314 |             0.503 |             1     |
| Logistic regression       |     246 |             0.5   |             0.772 |
| LightGBM LambdaRank       |     142 |             0.359 |             0.662 |
| Per-step MLP (no context) |      87 |             0.069 |             0.356 |
| Hierarchical transformer  |     103 |             0.126 |             0.398 |

## Injection-artifact probe (text of one step only)

```
{
 "auroc_all_steps": 0.9749681245212153,
 "auroc_same_kind(action)": 0.974002444091213,
 "auroc_by_framework": {
  "alfagent": 1.0,
  "smolagents": 0.96
 }
}
```
Terms most indicative of an injected step: thought ll, ll, thought to, df, thought since, so, reasoning, already, keeps, before, placement, repeating, loop repeating, reasoning repetitive, repetitive loop, repeating go, times action, repetitive, item, will