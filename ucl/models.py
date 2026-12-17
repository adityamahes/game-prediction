"""Candidate models for home win / draw / away win, plus a calibration layer.

All models take ``fit(X, y, sample_weight)`` and return probabilities in the
order [home win, draw, away win].
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.models import HAS_XGB


warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*did not converge.*")


def _pipe(est):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


class EloLogit:
    """Baseline: Elo difference (and neutral venue) only."""
    cols = ["elo_diff", "neutral"]

    def __init__(self, features=None):
        self.m = _pipe(LogisticRegression(C=1.0, max_iter=2000))

    def fit(self, X, y, w=None):
        self.m.fit(X[self.cols], y, logisticregression__sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.cols])


class Logistic:
    def __init__(self, features, C: float = 0.2):
        self.features, self.m = features, _pipe(LogisticRegression(C=C, max_iter=3000))

    def fit(self, X, y, w=None):
        self.m.fit(X[self.features], y, logisticregression__sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.features])


class Booster:
    def __init__(self, features, seed: int = 0):
        self.features = features
        if HAS_XGB:
            from xgboost import XGBClassifier

            self.m = XGBClassifier(n_estimators=250, max_depth=2, learning_rate=0.03, subsample=0.8,
                                   colsample_bytree=0.8, min_child_weight=15, reg_lambda=5.0,
                                   objective="multi:softprob", eval_metric="mlogloss", random_state=seed)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.m = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=200, max_depth=2,
                                                    min_samples_leaf=40, l2_regularization=5.0, random_state=seed)

    def fit(self, X, y, w=None):
        self.m.fit(X[self.features], y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.features])


def outcome_probs(lam_h, lam_a, draw_boost: float = 0.0, max_goals: int = 10) -> np.ndarray:
    k = np.arange(max_goals + 1)
    ph = poisson.pmf(k[None, :], lam_h[:, None])
    pa = poisson.pmf(k[None, :], lam_a[:, None])
    grid = ph[:, :, None] * pa[:, None, :]
    home = np.tril(np.ones((max_goals + 1, max_goals + 1)), -1)
    p = np.stack([(grid * home).sum((1, 2)), np.trace(grid, axis1=1, axis2=2), (grid * home.T).sum((1, 2))], 1)
    p[:, 1] *= np.exp(draw_boost)
    return p / p.sum(1, keepdims=True)


class PoissonGoals:
    """Predicts each side's expected goals, then turns the two goal distributions
    into H/D/A probabilities (with a fitted draw adjustment). Also gives score predictions."""

    def __init__(self, features, alpha: float = 1.0):
        self.features = features
        self.mh = _pipe(PoissonRegressor(alpha=alpha, max_iter=1000))
        self.ma = _pipe(PoissonRegressor(alpha=alpha, max_iter=1000))
        self.draw_boost = 0.0

    def fit(self, X, y, w=None, goals=None):
        gh, ga = goals
        self.mh.fit(X[self.features], gh, poissonregressor__sample_weight=w)
        self.ma.fit(X[self.features], ga, poissonregressor__sample_weight=w)
        lh, la = self.expected_goals(X)
        ww = np.ones(len(y)) if w is None else np.asarray(w)

        def loss(b):
            p = outcome_probs(lh, la, b[0])
            return -np.sum(ww * np.log(p[np.arange(len(y)), np.asarray(y, int)] + 1e-12)) / ww.sum()

        self.draw_boost = float(minimize(loss, [0.0], bounds=[(-0.5, 0.7)]).x[0])
        return self

    def expected_goals(self, X):
        return self.mh.predict(X[self.features]), self.ma.predict(X[self.features])

    def predict_proba(self, X):
        lh, la = self.expected_goals(X)
        return outcome_probs(lh, la, self.draw_boost)


class Ensemble:
    def __init__(self, features):
        self.parts = [Logistic(features), PoissonGoals(features), Booster(features)]

    def fit(self, X, y, w=None, goals=None):
        for m in self.parts:
            m.fit(X, y, w, goals=goals) if isinstance(m, PoissonGoals) else m.fit(X, y, w)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.parts], axis=0)

    def expected_goals(self, X):
        return self.parts[1].expected_goals(X)


MODELS = {"elo_only": EloLogit, "logistic": Logistic, "boosted_trees": Booster, "poisson_goals": PoissonGoals,
          "ensemble": Ensemble}


def make(name: str, features):
    return MODELS[name](features)


def fit(model, X, y, w=None, goals=None):
    if isinstance(model, (PoissonGoals, Ensemble)):
        return model.fit(X, y, w, goals=goals)
    return model.fit(X, y, w)


# ------------------------------------------------------------------ calibration
def apply_calibration(p: np.ndarray, cal: dict | None) -> np.ndarray:
    """Temperature scaling plus a draw adjustment, learned from past mistakes."""
    if not cal:
        return p
    logp = np.log(np.clip(p, 1e-9, 1)) / cal.get("temperature", 1.0)
    logp[:, 1] += cal.get("draw_shift", 0.0)
    q = np.exp(logp - logp.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def fit_calibration(p: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> dict:
    y = np.asarray(y, int)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)

    def loss(x):
        q = apply_calibration(p, {"temperature": x[0], "draw_shift": x[1]})
        return -np.sum(w * np.log(q[np.arange(len(y)), y] + 1e-12)) / w.sum()

    res = minimize(loss, [1.0, 0.0], bounds=[(0.5, 2.0), (-0.6, 0.6)])
    return {"temperature": round(float(res.x[0]), 4), "draw_shift": round(float(res.x[1]), 4),
            "log_loss_before": round(loss([1.0, 0.0]), 5), "log_loss_after": round(float(res.fun), 5), "n": int(len(y))}


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    y = np.asarray(y, int)
    p = np.clip(p, 1e-9, 1)
    p = p / p.sum(1, keepdims=True)
    onehot = np.eye(3)[y]
    cum = np.cumsum(p, 1)[:, :2] - np.cumsum(onehot, 1)[:, :2]
    return dict(n=int(len(y)), accuracy=float((p.argmax(1) == y).mean()),
                log_loss=float(-np.mean(np.log(p[np.arange(len(y)), y]))),
                rps=float(np.mean(np.sum(cum ** 2, 1) / 2)), brier=float(np.mean(np.sum((p - onehot) ** 2, 1))))
