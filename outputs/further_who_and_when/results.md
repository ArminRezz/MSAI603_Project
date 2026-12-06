# Results on the `who_and_when` split (181 runs, 138 task groups)

| model               | family            | top-1 [95% CI]      |   top3 |   within1 |   mrr |
|:--------------------|:------------------|:--------------------|-------:|----------:|------:|
| Random step         | heuristic         | 9.6% [9.0%, 10.4%]  |  0.289 |     0.269 | 0.271 |
| First step          | heuristic         | 11.6% [7.0%, 16.2%] |  0.376 |     0.304 | 0.324 |
| Last step           | heuristic         | 3.9% [1.1%, 6.7%]   |  0.177 |     0.138 | 0.212 |
| First tool error    | heuristic         | 11.6% [7.7%, 16.2%] |  0.298 |     0.331 | 0.296 |
| Positional prior    | heuristic         | 3.0% [1.1%, 5.3%]   |  0.251 |     0.14  | 0.224 |
| Logistic regression | per-step features | 5.5% [2.3%, 9.2%]   |  0.138 |     0.221 | 0.212 |
| LightGBM LambdaRank | per-step features | 7.2% [3.9%, 10.9%]  |  0.343 |     0.204 | 0.279 |
| TF-IDF              | per-step text     | 4.4% [1.7%, 7.6%]   |  0.18  |     0.139 | 0.201 |

## Paired comparisons (same runs)

| comparison                                 |   diff_top1 |   diff_ci_lo |   diff_ci_hi | only_first/second_right   |   mcnemar_p |
|:-------------------------------------------|------------:|-------------:|-------------:|:--------------------------|------------:|
| LightGBM LambdaRank vs Logistic regression |      0.0166 |      -0.033  |       0.0618 | 11/8                      |      0.6476 |
| Logistic regression vs TF-IDF              |      0.011  |      -0.0333 |       0.0529 | 8/6                       |      0.7905 |

## Top-1 by framework

| framework      |   runs |   Random step |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |
|:---------------|-------:|--------------:|-------------------:|----------------------:|----------------------:|---------:|
| ww_algorithm   |    126 |         0.12  |              0.008 |                 0.063 |                 0.087 |    0.04  |
| ww_handcrafted |     55 |         0.042 |              0.082 |                 0.036 |                 0.036 |    0.055 |

## Top-1 by run length

| T     |   runs |   Positional prior |   Logistic regression |   LightGBM LambdaRank |   TF-IDF |
|:------|-------:|-------------------:|----------------------:|----------------------:|---------:|
| 1-5   |      7 |              0.143 |                 0     |                 0     |    0.143 |
| 6-10  |    123 |              0.016 |                 0.065 |                 0.098 |    0.049 |
| 11-20 |     13 |              0.154 |                 0     |                 0     |    0     |
| 21-40 |     12 |              0.042 |                 0     |                 0.083 |    0.083 |
| 41+   |     26 |              0     |                 0.077 |                 0     |    0     |

## Where wrong predictions land (symptom-instead-of-cause check)

|                     |   wrong |   one_after_label |   any_after_label |
|:--------------------|--------:|------------------:|------------------:|
| Positional prior    |     177 |             0.096 |             0.972 |
| Logistic regression |     171 |             0.105 |             0.655 |
| LightGBM LambdaRank |     168 |             0.095 |             0.655 |
| TF-IDF              |     173 |             0.046 |             0.746 |