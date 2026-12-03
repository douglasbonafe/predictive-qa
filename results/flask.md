## flask

2029 commits touching code, 20.7% labeled bug-inducing by SZZ. 5 rolling folds, each trained on the past and tested on the next 8% of history.

| Ranker | auc | recall@20%commits | recall@20%effort | commits opened @20%effort |
|---|---|---|---|---|
| random | 0.49 ± 0.06 | 0.22 ± 0.04 | 0.29 ± 0.14 | 0.27 ± 0.15 |
| largest change first | 0.77 ± 0.04 | 0.49 ± 0.07 | 0.01 ± 0.02 | 0.00 ± 0.00 |
| smallest change first | 0.23 ± 0.04 | 0.04 ± 0.03 | 0.65 ± 0.23 | 0.86 ± 0.08 |
| logistic regression | 0.73 ± 0.06 | 0.41 ± 0.12 | 0.07 ± 0.06 | 0.02 ± 0.03 |
| logistic regression / churn | 0.29 ± 0.03 | 0.02 ± 0.02 | 0.68 ± 0.21 | 0.81 ± 0.12 |
| logistic regression, no size features | 0.62 ± 0.05 | 0.30 ± 0.09 | 0.04 ± 0.02 | 0.03 ± 0.03 |
| gradient boosting | 0.69 ± 0.05 | 0.39 ± 0.07 | 0.19 ± 0.11 | 0.13 ± 0.12 |
| gradient boosting / churn | 0.42 ± 0.08 | 0.14 ± 0.05 | 0.56 ± 0.22 | 0.61 ± 0.20 |

Same models, shuffled split, labels taken from today (the leaky way):

| Ranker | auc | recall@20%commits | recall@20%effort | commits opened @20%effort |
|---|---|---|---|---|
| logistic regression | 0.81 | 0.53 | 0.01 | 0.00 |
| gradient boosting | 0.79 | 0.49 | 0.32 | 0.09 |
