"""Training and evaluation.

The evaluation is the part worth reading. Two rules keep it honest:

1. Time-ordered splits. You train on the past and test on the future,
   because that is the only thing the model will ever be asked to do.
2. As-of labels. A training commit counts as buggy only if the fix that
   exposed it had already landed by the training cutoff. Using today's
   labels for old training data leaks the future into the model.

`evaluate_naive` breaks both rules on purpose, so you can see how much the
numbers inflate when you do.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS
from .metrics import summarize

SIZE_FEATURES = ("la", "ld", "lt")
LOG_FEATURES = ["la", "ld", "lt", "ns", "nd", "nf", "ndev", "age", "nuc", "exp", "rexp", "sexp", "pfix"]


def design_matrix(df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURE_COLUMNS].astype(float).copy()
    # Counts are heavily skewed; log1p is the standard fix in the JIT literature.
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES].clip(lower=0))
    return X.to_numpy()


def labels_as_of(df: pd.DataFrame, cutoff: int) -> np.ndarray:
    fixed_at = df["fixed_at"]
    return (fixed_at.notna() & (fixed_at <= cutoff)).to_numpy(dtype=int)


def labels_final(df: pd.DataFrame) -> np.ndarray:
    return df["fixed_at"].notna().to_numpy(dtype=int)


def make_logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def make_boosting():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, class_weight="balanced", random_state=7,
    )


def _rankers(train: pd.DataFrame, y_train: np.ndarray, test: pd.DataFrame) -> dict[str, np.ndarray]:
    X_tr, X_te = design_matrix(train), design_matrix(test)
    churn = test["churn"].to_numpy(dtype=float)
    lr = make_logistic().fit(X_tr, y_train)
    gb = make_boosting().fit(X_tr, y_train)
    p_lr = lr.predict_proba(X_te)[:, 1]
    p_gb = gb.predict_proba(X_te)[:, 1]
    # Ablation: the same model without the size features, to see what the rest adds.
    keep = [k for k, name in enumerate(FEATURE_COLUMNS) if name not in SIZE_FEATURES]
    p_lr_nosize = make_logistic().fit(X_tr[:, keep], y_train).predict_proba(X_te[:, keep])[:, 1]
    rng = np.random.default_rng(0)
    return {
        "random": rng.random(len(test)),
        "largest change first": churn,
        "smallest change first": 1.0 / (churn + 1.0),
        "logistic regression": p_lr,
        "logistic regression / churn": p_lr / (churn + 1.0),
        "logistic regression, no size features": p_lr_nosize,
        "gradient boosting": p_gb,
        "gradient boosting / churn": p_gb / (churn + 1.0),
    }


@dataclass
class FoldResult:
    cutoff: float
    n_train: int
    n_test: int
    test_bug_rate: float
    scores: dict[str, dict[str, float]] = field(default_factory=dict)


def evaluate_rolling(
    df: pd.DataFrame,
    cutoffs: tuple[float, ...] = (0.40, 0.48, 0.56, 0.64, 0.72),
    window: float = 0.08,
) -> list[FoldResult]:
    """Rolling-origin evaluation: train on [0, c), test on [c, c + window).

    The newest slice of history is never used as test data, because its bugs
    have not been found yet and its labels are mostly wrong (all clean).
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    y_final = labels_final(df)
    results = []
    for c in cutoffs:
        i, j = int(c * n), int((c + window) * n)
        train, test = df.iloc[:i], df.iloc[i:j]
        cutoff_ts = int(train["timestamp"].iloc[-1])
        y_tr = labels_as_of(train, cutoff_ts)
        y_te = y_final[i:j]
        effort = test["churn"].to_numpy(dtype=float)
        fold = FoldResult(c, len(train), len(test), float(y_te.mean()))
        if y_tr.sum() < 10 or y_te.sum() < 5:
            results.append(fold)
            continue
        for name, score in _rankers(train, y_tr, test).items():
            fold.scores[name] = summarize(y_te, score, effort)
        results.append(fold)
    return results


def evaluate_naive(df: pd.DataFrame, seed: int = 0) -> dict[str, dict[str, float]]:
    """Shuffled split with today's labels. Do not ship numbers from this."""
    y = labels_final(df)
    train, test, y_tr, y_te = train_test_split(df, y, test_size=0.3, random_state=seed, stratify=y)
    effort = test["churn"].to_numpy(dtype=float)
    return {name: summarize(y_te, s, effort) for name, s in _rankers(train, y_tr, test).items()}


@dataclass
class RiskModel:
    pipeline: object
    threshold: float
    trained_until: int
    bug_rate: float

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(design_matrix(df))[:, 1]

    def explain(self, row: pd.DataFrame, top: int = 3) -> list[tuple[str, float]]:
        """Features that push this commit's risk up, largest contribution first.

        Only features that are above their training average count. A feature
        that is *below* average with a negative weight also raises the logit,
        but "is a fix" is a confusing reason to give for a commit that is not one.
        """
        scaler, lr = self.pipeline.named_steps["standardscaler"], self.pipeline.named_steps["logisticregression"]
        z = scaler.transform(design_matrix(row))[0]
        contrib = z * lr.coef_[0]
        idx = np.argsort(-contrib)[:top]
        return [(FEATURE_COLUMNS[k], float(contrib[k])) for k in idx if contrib[k] > 0 and z[k] > 0]

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str) -> "RiskModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def train(df: pd.DataFrame, maturity_days: int = 180, review_budget: float = 0.2) -> RiskModel:
    """Train on everything old enough to have trustworthy labels.

    Commits from the last `maturity_days` are dropped: if a bug in them exists,
    it probably hasn't been fixed yet, so they would all look clean.
    The high-risk threshold is the score of the top `review_budget` slice.
    """
    df = df.sort_values("timestamp")
    horizon = int(df["timestamp"].max()) - maturity_days * 86_400
    mature = df[df["timestamp"] <= horizon]
    y = labels_final(mature)
    pipeline = make_logistic().fit(design_matrix(mature), y)
    scores = pipeline.predict_proba(design_matrix(mature))[:, 1]
    threshold = float(np.quantile(scores, 1 - review_budget))
    return RiskModel(pipeline, threshold, horizon, float(y.mean()))
