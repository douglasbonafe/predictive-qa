"""Ranking metrics that match how the output is actually used.

Nobody reviews "all commits with p > 0.5". A reviewer has a fixed budget of
attention and spends it top-down. So the question that matters is: if I
inspect the riskiest X% of the work, how many of the bad commits did I catch?

Two budgets are reported:

  recall@20%commits  review the top 20% of commits, regardless of size
  recall@20%effort   review commits top-down until you have read 20% of all
                     changed lines (Kamei et al. call this effort-aware)

The second one is the honest one. A model that just flags big commits looks
great on the first metric and costs you most of your review time.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _order(score: np.ndarray, effort: np.ndarray) -> np.ndarray:
    # Highest score first; on ties prefer the cheaper commit.
    return np.lexsort((effort, -score))


def recall_at_commits(y: np.ndarray, score: np.ndarray, effort: np.ndarray, budget: float = 0.2) -> float:
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(round(budget * len(y))))
    top = _order(score, effort)[:k]
    return float(y[top].sum() / y.sum())


def recall_at_effort(y: np.ndarray, score: np.ndarray, effort: np.ndarray, budget: float = 0.2) -> float:
    if y.sum() == 0:
        return float("nan")
    order = _order(score, effort)
    spent = np.cumsum(effort[order])
    within = spent <= budget * effort.sum()
    return float(y[order][within].sum() / y.sum())


def commits_at_effort(score: np.ndarray, effort: np.ndarray, budget: float = 0.2) -> float:
    """Share of commits you had to open to spend the effort budget.

    This is the catch in effort-aware metrics. Ranking tiny commits first
    reads few lines but opens a huge number of commits, and every opened
    commit costs a context switch. Report it next to recall@effort, always.
    """
    order = _order(score, np.asarray(effort))
    spent = np.cumsum(effort[order])
    return float((spent <= budget * effort.sum()).mean())


def auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def summarize(y: np.ndarray, score: np.ndarray, effort: np.ndarray) -> dict[str, float]:
    return {
        "auc": auc(y, score),
        "recall@20%commits": recall_at_commits(y, score, effort),
        "recall@20%effort": recall_at_effort(y, score, effort),
        "commits opened @20%effort": commits_at_effort(score, effort),
    }
