# Results on the `heldout_framework` split (392 runs, 140 task groups)

| model               | family            | top-1 [95% CI]       |   top3 |   within1 |   mrr |
|:--------------------|:------------------|:---------------------|-------:|----------:|------:|
| Random step         | heuristic         | 22.6% [20.9%, 24.4%] |  0.673 |     0.489 | 0.469 |
| First step          | heuristic         | 11.7% [9.1%, 14.4%]  |  0.638 |     0.202 | 0.36  |
| Last step           | heuristic         | 60.7% [55.2%, 66.7%] |  0.75  |     0.709 | 0.711 |
| First tool error    | heuristic         | 56.4% [50.4%, 63.4%] |  0.732 |     0.691 | 0.676 |
| Positional prior    | heuristic         | 59.9% [54.3%, 65.9%] |  0.802 |     0.713 | 0.717 |
| Logistic regression | per-step features | 55.4% [49.6%, 61.6%] |  0.745 |     0.702 | 0.683 |
| LightGBM LambdaRank | per-step features | 70.7% [64.8%, 77.3%] |  0.86  |     0.776 | 0.796 |
| TF-IDF              | per-step text     | 80.1% [75.8%, 84.9%] |  0.92  |     0.858 | 0.864 |

## Paired comparisons (same runs)

| comparison                                 |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right   | mcnemar_p   |
|:-------------------------------------------|------------:|-------------:|-------------:|:--------------------------|:------------|
| LightGBM LambdaRank vs Logistic regression |      0.1531 |       0.1087 |       0.2    | 70/10                     | <0.0001     |
| Logistic regression vs TF-IDF              |     -0.2474 |      -0.293  |      -0.2011 | 4/101                     | <0.0001     |

## Top-1 by framework

| framework    |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |
|:-------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|---------:|
| magentic-one |    392 |         0.226 |              0.599 |                 0.554 |                 0.707 |    0.801 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |
|:------|-------:|-------------------:|----------------------:|----------------------:|---------:|
| 1-5   |    233 |              0.841 |                 0.798 |                 0.906 |    0.914 |
| 6-10  |     99 |              0.263 |                 0.212 |                 0.505 |    0.697 |
| 11-20 |     57 |              0.228 |                 0.175 |                 0.281 |    0.544 |
| 21-40 |      3 |              0     |                 0     |                 0     |    0.333 |
| 41+   |      0 |            nan     |               nan     |               nan     |  nan     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                     |   wrong |   one_after_label |   any_after_label |
|:--------------------|--------:|------------------:|------------------:|
| Positional prior    |     160 |             0.206 |             0.9   |
| Logistic regression |     175 |             0.217 |             0.794 |
| LightGBM LambdaRank |     115 |             0.122 |             0.617 |
| TF-IDF              |      78 |             0.244 |             0.846 |