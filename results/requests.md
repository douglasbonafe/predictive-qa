## requests

2830 commits touching code, 17.7% labeled bug-inducing by SZZ. 5 rolling folds, each trained on the past and tested on the next 8% of history.

| Ranker | auc | recall@20%commits | recall@20%effort | commits opened @20%effort |
|---|---|---|---|---|
| random | 0.50 ± 0.05 | 0.19 ± 0.04 | 0.37 ± 0.15 | 0.39 ± 0.14 |
| largest change first | 0.69 ± 0.06 | 0.34 ± 0.10 | 0.00 ± 0.00 | 0.00 ± 0.01 |
| smallest change first | 0.31 ± 0.06 | 0.05 ± 0.02 | 0.78 ± 0.17 | 0.85 ± 0.12 |
| logistic regression | 0.69 ± 0.05 | 0.34 ± 0.09 | 0.03 ± 0.04 | 0.02 ± 0.02 |
| logistic regression / churn | 0.35 ± 0.06 | 0.07 ± 0.05 | 0.78 ± 0.16 | 0.85 ± 0.12 |
| logistic regression, no size features | 0.60 ± 0.07 | 0.29 ± 0.10 | 0.15 ± 0.25 | 0.10 ± 0.14 |
| gradient boosting | 0.62 ± 0.06 | 0.30 ± 0.08 | 0.22 ± 0.08 | 0.15 ± 0.05 |
| gradient boosting / churn | 0.46 ± 0.05 | 0.15 ± 0.04 | 0.71 ± 0.21 | 0.72 ± 0.21 |

Same models, shuffled split, labels taken from today (the leaky way):

| Ranker | auc | recall@20%commits | recall@20%effort | commits opened @20%effort |
|---|---|---|---|---|
| logistic regression | 0.75 | 0.46 | 0.03 | 0.01 |
| gradient boosting | 0.74 | 0.46 | 0.25 | 0.07 |
