"""Time-ordered evaluation, training cutoffs and the risk model."""

import numpy as np
import pandas as pd
import pytest

import predictive_qa.model as model_mod
from predictive_qa.features import FEATURE_COLUMNS
from predictive_qa.metrics import auc, commits_at_effort, recall_at_commits, recall_at_effort
from predictive_qa.model import evaluate_rolling, train


def synthetic_frame(n=400, seed=0, day=86_400):
    """Bugs depend on lines added only; fixes land 30 days after the commit."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 5, n).astype(float) for c in FEATURE_COLUMNS})
    df["la"] = rng.integers(1, 400, n).astype(float)
    df["timestamp"] = np.arange(n) * day
    df["churn"] = df["la"] + df["ld"]
    buggy = df["la"] > 250
    df["fixed_at"] = np.where(buggy, df["timestamp"] + 30 * day, np.nan)
    df["sha"] = [f"c{i}" for i in range(n)]
    return df


def test_rolling_training_labels_only_use_fixes_known_at_cutoff(monkeypatch):
    df = synthetic_frame()
    seen = []

    def spy(train, y_train, test):
        seen.append((train, y_train, test))
        return {"constant": np.zeros(len(test))}

    monkeypatch.setattr(model_mod, "_rankers", spy)
    evaluate_rolling(df, cutoffs=(0.5,), window=0.1)
    train_df, y_train, test_df = seen[0]
    cutoff = train_df["timestamp"].max()
    # Buggy commits from the last 30 days before the cutoff were not fixed yet.
    recent_buggy = (train_df["timestamp"] > cutoff - 30 * 86_400) & train_df["fixed_at"].notna()
    assert recent_buggy.sum() > 0
    assert y_train[recent_buggy.to_numpy()].sum() == 0
    assert y_train[(~recent_buggy & train_df["fixed_at"].notna()).to_numpy()].all()
    assert test_df["timestamp"].min() > cutoff


def test_train_drops_immature_history_and_learns_signal():
    df = synthetic_frame()
    m = train(df, maturity_days=60, review_budget=0.2)
    assert m.trained_until == df["timestamp"].max() - 60 * 86_400
    small = df.iloc[[0]].assign(la=5.0)
    big = df.iloc[[0]].assign(la=390.0)
    assert m.score(big)[0] > m.score(small)[0]
    assert m.score(big)[0] >= m.threshold
    assert m.explain(big)[0][0] == "la"


def test_threshold_flags_about_the_review_budget():
    df = synthetic_frame()
    m = train(df, maturity_days=0, review_budget=0.2)
    flagged = (m.score(df) >= m.threshold).mean()
    assert 0.15 <= flagged <= 0.25


def test_ties_are_broken_by_cheaper_commit_first():
    y = np.array([0, 1])
    score = np.array([0.5, 0.5])
    effort = np.array([50.0, 10.0])
    assert recall_at_commits(y, score, effort, budget=0.5) == 1.0


def test_effort_budget_stops_before_overspending():
    y = np.array([1, 1, 0])
    score = np.array([0.9, 0.8, 0.1])
    effort = np.array([15.0, 10.0, 75.0])
    # 20 lines of budget: the first commit (15) fits, the second would make 25.
    assert recall_at_effort(y, score, effort) == 0.5
    assert commits_at_effort(score, effort) == pytest.approx(1 / 3)


def test_auc_is_nan_with_one_class():
    assert np.isnan(auc(np.array([1, 1]), np.array([0.1, 0.2])))
    assert auc(np.array([0, 1]), np.array([0.1, 0.2])) == 1.0


def test_explain_only_names_features_that_are_elevated():
    df = synthetic_frame()
    m = train(df, maturity_days=0)
    small = df.iloc[[0]].assign(la=5.0)
    names = [name for name, _ in m.explain(small, top=len(FEATURE_COLUMNS))]
    assert "la" not in names
    z = m.pipeline.named_steps["standardscaler"].transform(model_mod.design_matrix(small))[0]
    for name in names:
        assert z[FEATURE_COLUMNS.index(name)] > 0


def test_train_excludes_recent_commits_whose_bugs_are_not_found_yet():
    df = synthetic_frame(n=400)
    df.loc[df.index[-100:], "fixed_at"] = np.nan  # the last 100 days look clean
    m = train(df, maturity_days=100)
    mature = df[df["timestamp"] <= df["timestamp"].max() - 100 * 86_400]
    assert len(mature) == 300
    assert m.bug_rate == pytest.approx(mature["fixed_at"].notna().mean())
