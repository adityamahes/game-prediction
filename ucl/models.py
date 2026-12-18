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


XGB_DEFAULTS = dict(n_estimators=250, max_depth=2, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=15, reg_lambda=5.0)


class Booster:
    def __init__(self, features, seed: int = 0, **xgb):
        self.features = features
        if HAS_XGB:
            from xgboost import XGBClassifier

            self.m = XGBClassifier(**{**XGB_DEFAULTS, **xgb}, objective="multi:softprob", eval_metric="mlogloss",
                                   random_state=seed)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.m = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=200, max_depth=2,
                                                    min_samples_leaf=40, l2_regularization=5.0, random_state=seed)

    def _x(self, X):
        # a column with no values at all in training (e.g. line-ups before they were recorded) is set to
        # zero, which the trees then ignore; some tree libraries refuse all-missing columns
        X = X[self.features].astype(float)
        return X.fillna({c: 0.0 for c in self.empty}) if self.empty else X

    def fit(self, X, y, w=None):
        self.empty = [c for c in self.features if X[c].isna().all()]
        self.m.fit(self._x(X), y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._x(X))


def outcome_probs(lam_h, lam_a, draw_boost: float = 0.0, max_goals: int = 10) -> np.ndarray:
    k = np.arange(max_goals + 1)
    ph = poisson.pmf(k[None, :], lam_h[:, None])
    pa = poisson.pmf(k[None, :], lam_a[:, None])
    grid = ph[:, :, None] * pa[:, None, :]
    home = np.tril(np.ones((max_goals + 1, max_goals + 1)), -1)
    p = np.stack([(grid * home).sum((1, 2)), np.trace(grid, axis1=1, axis2=2), (grid * home.T).sum((1, 2))], 1)
    p[:, 1] *= np.exp(draw_boost)
    return p / p.sum(1, keepdims=True)


def _goal_trees(seed, trees):
    t = {**dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=20, reg_lambda=5.0), **trees}
    if HAS_XGB:
        from xgboost import XGBRegressor

        return XGBRegressor(objective="count:poisson", random_state=seed, **t)
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(loss="poisson", learning_rate=t["learning_rate"], max_iter=t["n_estimators"],
                                         max_depth=t["max_depth"], min_samples_leaf=t["min_child_weight"] * 2,
                                         l2_regularization=t["reg_lambda"], random_state=seed)


class PoissonGoals:
    """Predicts each side's expected goals, then turns the two goal distributions
    into H/D/A probabilities (with a fitted draw adjustment). Also gives score predictions."""

    def __init__(self, features, alpha: float = 1.0, goals: str = "linear", seed: int = 0, **trees):
        self.features, self.goals = features, goals
        if goals == "trees":  # gradient-boosted trees with a Poisson objective: goals as a non-linear function
            self.mh, self.ma = _goal_trees(seed, trees), _goal_trees(seed, trees)
        else:
            self.mh = _pipe(PoissonRegressor(alpha=alpha, max_iter=1000))
            self.ma = _pipe(PoissonRegressor(alpha=alpha, max_iter=1000))
        self.draw_boost = 0.0

    def _fit_goals(self, X, gh, ga, w):
        if self.goals == "trees":
            self.empty = [c for c in self.features if X[c].isna().all()]
            Xf = self._xt(X)
            self.mh.fit(Xf, gh, sample_weight=w)
            self.ma.fit(Xf, ga, sample_weight=w)
        else:
            self.mh.fit(X[self.features], gh, poissonregressor__sample_weight=w)
            self.ma.fit(X[self.features], ga, poissonregressor__sample_weight=w)

    def fit(self, X, y, w=None, goals=None):
        gh, ga = goals
        self._fit_goals(X, gh, ga, w)
        lh, la = self.expected_goals(X)
        ww = np.ones(len(y)) if w is None else np.asarray(w)

        def loss(b):
            p = outcome_probs(lh, la, b[0])
            return -np.sum(ww * np.log(p[np.arange(len(y)), np.asarray(y, int)] + 1e-12)) / ww.sum()

        self.draw_boost = float(minimize(loss, [0.0], bounds=[(-0.5, 0.7)]).x[0])
        return self

    def _xt(self, X):
        Xf = X[self.features].astype(float)
        empty = getattr(self, "empty", [])
        return Xf.fillna({c: 0.0 for c in empty}) if empty else Xf

    def expected_goals(self, X):
        Xf = self._xt(X) if self.goals == "trees" else X[self.features]
        return np.clip(self.mh.predict(Xf), 0.05, None), np.clip(self.ma.predict(Xf), 0.05, None)

    def predict_proba(self, X):
        lh, la = self.expected_goals(X)
        return outcome_probs(lh, la, self.draw_boost)


class Ensemble:
    def __init__(self, features, logistic: dict | None = None, poisson: dict | None = None,
                 booster: dict | None = None):
        self.parts = [Logistic(features, **(logistic or {})), PoissonGoals(features, **(poisson or {})),
                      Booster(features, **(booster or {}))]

    def fit(self, X, y, w=None, goals=None):
        for m in self.parts:
            m.fit(X, y, w, goals=goals) if isinstance(m, PoissonGoals) else m.fit(X, y, w)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.parts], axis=0)

    def expected_goals(self, X):
        return self.parts[1].expected_goals(X)


RATING_FEATURES = ["elo_diff", "elo_expect", "pi_gd", "home_pi_home", "away_pi_away", "squad_value_diff", "neutral"]


class OrderedLogit:
    """Ordered logistic regression: one latent 'home strength' score, two cut-points split it into
    away win < draw < home win. An Elo ordered logit was the best model in the 2017 Soccer Prediction
    Challenge follow-up studies (Robberechts & Davis), beating the ML entries on RPS."""

    def __init__(self, features, l2: float = 1.0):
        self.features = [f for f in features if f in RATING_FEATURES] or ["elo_diff", "neutral"]
        self.l2 = l2
        self.prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())

    def fit(self, X, y, w=None):
        Z = self.prep.fit_transform(X[self.features])
        yo = 2 - np.asarray(y, int)  # 0 = away win, 1 = draw, 2 = home win
        w = np.ones(len(yo)) if w is None else np.asarray(w, float)
        k = Z.shape[1]

        def nll(params):
            beta, c0, d = params[:k], params[k], params[k + 1]
            c1 = c0 + np.exp(d)
            eta = Z @ beta
            p = self._probs(eta, c0, c1)
            ll = np.log(np.clip(p[np.arange(len(yo)), yo], 1e-12, 1))
            return -(w * ll).sum() / w.sum() + self.l2 * (beta @ beta) / len(yo)

        res = minimize(nll, np.r_[np.zeros(k), -0.6, np.log(0.6)], method="L-BFGS-B")
        self.beta, self.c0, self.c1 = res.x[:k], res.x[k], res.x[k] + np.exp(res.x[k + 1])
        return self

    @staticmethod
    def _probs(eta, c0, c1):
        s = lambda t: 1 / (1 + np.exp(-t))
        p_away = s(c0 - eta)
        p_le_draw = s(c1 - eta)
        return np.stack([p_away, p_le_draw - p_away, 1 - p_le_draw], 1)

    def predict_proba(self, X):
        p = self._probs(self.prep.transform(X[self.features]) @ self.beta, self.c0, self.c1)
        return p[:, ::-1]  # back to [home, draw, away]


def dixon_coles_probs(lam_h, lam_a, rho: float, max_goals: int = 10) -> np.ndarray:
    k = np.arange(max_goals + 1)
    grid = poisson.pmf(k[None, :], lam_h[:, None])[:, :, None] * poisson.pmf(k[None, :], lam_a[:, None])[:, None, :]
    # Dixon & Coles (1997) correction to the four low scores, where independent Poisson is off
    grid[:, 0, 0] *= 1 - lam_h * lam_a * rho
    grid[:, 0, 1] *= 1 + lam_h * rho
    grid[:, 1, 0] *= 1 + lam_a * rho
    grid[:, 1, 1] *= 1 - rho
    grid = np.clip(grid, 0, None)
    home = np.tril(np.ones((max_goals + 1, max_goals + 1)), -1)
    p = np.stack([(grid * home).sum((1, 2)), np.trace(grid, axis1=1, axis2=2), (grid * home.T).sum((1, 2))], 1)
    return p / p.sum(1, keepdims=True)


class DixonColes(PoissonGoals):
    """Poisson goals for each side (from all features), joined with the Dixon-Coles low-score
    dependence parameter rho fitted by maximum likelihood. Best of the Poisson family for the
    new Champions League format in a 2025 out-of-sample comparison."""

    def fit(self, X, y, w=None, goals=None):
        gh, ga = goals
        self._fit_goals(X, gh, ga, w)
        lh, la = self.expected_goals(X)
        gh, ga = np.asarray(gh, int), np.asarray(ga, int)
        ww = np.ones(len(gh)) if w is None else np.asarray(w)

        def nll(r):
            rho = r[0]
            tau = np.ones(len(gh))
            tau[(gh == 0) & (ga == 0)] = (1 - lh * la * rho)[(gh == 0) & (ga == 0)]
            tau[(gh == 0) & (ga == 1)] = (1 + lh * rho)[(gh == 0) & (ga == 1)]
            tau[(gh == 1) & (ga == 0)] = (1 + la * rho)[(gh == 1) & (ga == 0)]
            tau[(gh == 1) & (ga == 1)] = 1 - rho
            return -np.sum(ww * np.log(np.clip(tau, 1e-9, None)))

        self.rho = float(minimize(nll, [0.0], bounds=[(-0.25, 0.25)]).x[0])
        return self

    def predict_proba(self, X):
        lh, la = self.expected_goals(X)
        return dixon_coles_probs(lh, la, self.rho)


class CatBoost:
    """CatBoost on all features; CatBoost on pi-ratings was the strongest win/draw/loss model in
    Yeung et al. (2023). Falls back to the XGBoost model if catboost isn't installed."""

    def __init__(self, features, seed: int = 0):
        self.features = features
        try:
            from catboost import CatBoostClassifier

            self.m = CatBoostClassifier(iterations=500, depth=4, learning_rate=0.03, l2_leaf_reg=6,
                                        loss_function="MultiClass", random_seed=seed, verbose=0,
                                        allow_writing_files=False, thread_count=2)
        except ImportError:
            self.m = Booster(features, seed).m

    def _x(self, X):
        # a column with no values at all in training (e.g. line-ups before they were recorded) is set to
        # zero, which the trees then ignore; some tree libraries refuse all-missing columns
        X = X[self.features].astype(float)
        return X.fillna({c: 0.0 for c in self.empty}) if self.empty else X

    def fit(self, X, y, w=None):
        self.empty = [c for c in self.features if X[c].isna().all()]
        self.m.fit(self._x(X), y, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._x(X))


class KNN:
    """k-nearest neighbours on rating features: the model that topped the 2017 Soccer Prediction
    Challenge (Berrar et al.) and did well again in 2023. Probabilities are the outcome shares of
    the k most similar past games."""

    def __init__(self, features, k: int = 150):
        self.features = [f for f in features if f in RATING_FEATURES] or ["elo_diff", "neutral"]
        self.k = k
        self.m = None

    def fit(self, X, y, w=None):
        from sklearn.neighbors import KNeighborsClassifier

        self.m = _pipe(KNeighborsClassifier(n_neighbors=min(self.k, max(5, len(X) // 10))))
        self.m.fit(X[self.features], y)
        return self

    def predict_proba(self, X):
        p = self.m.predict_proba(X[self.features])
        return (p * 0.97 + 0.01)  # never 0%: a draw can always happen


class NeuralNet:
    """Small multi-layer perceptron (two hidden layers, strong weight decay, early stopping).
    The literature finds deep models don't beat boosted trees on match-level data; this checks."""

    def __init__(self, features, seed: int = 0):
        from sklearn.neural_network import MLPClassifier

        self.features = features
        self.m = _pipe(MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.05, learning_rate_init=0.003,
                                     early_stopping=True, validation_fraction=0.15, max_iter=400,
                                     random_state=seed))

    def fit(self, X, y, w=None):
        self.m.fit(X[self.features], y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[self.features])


class Stacked:
    """Weighted blend of several models, with weights learned from their earlier out-of-sample
    predictions (see backtest.py)."""

    def __init__(self, features, parts: list[str], weights: list[float]):
        self.names, self.weights = parts, np.asarray(weights, float) / np.sum(weights)
        self.parts = [MODELS[n](features) for n in parts]

    def fit(self, X, y, w=None, goals=None):
        for m in self.parts:
            fit(m, X, y, w, goals)
        return self

    def predict_proba(self, X):
        return np.tensordot(self.weights, np.stack([m.predict_proba(X) for m in self.parts]), axes=1)

    def expected_goals(self, X):
        for m in self.parts:
            if hasattr(m, "expected_goals"):
                return m.expected_goals(X)
        raise AttributeError("no goals model in the blend")


def blend_weights(prob_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Convex weights minimising log loss of the blended probabilities."""
    P = np.stack(prob_list)
    y = np.asarray(y, int)

    def loss(z):
        wts = np.exp(z) / np.exp(z).sum()
        p = np.tensordot(wts, P, axes=1)
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))

    z = minimize(loss, np.zeros(len(prob_list)), method="Nelder-Mead", options=dict(maxiter=2000)).x
    return np.exp(z) / np.exp(z).sum()


MODELS = {"elo_only": EloLogit, "logistic": Logistic, "boosted_trees": Booster, "poisson_goals": PoissonGoals,
          "ensemble": Ensemble, "ordered_logit": OrderedLogit, "dixon_coles": DixonColes, "catboost": CatBoost,
          "knn": KNN, "neural_net": NeuralNet,
          "boosted_goals": lambda f, **k: PoissonGoals(f, goals="trees", **k),
          "boosted_dixon_coles": lambda f, **k: DixonColes(f, goals="trees", **k)}
TUNABLE = {"logistic", "boosted_trees", "poisson_goals", "dixon_coles", "ensemble", "boosted_goals", "boosted_dixon_coles"}


def make(name: str, features, stack: dict | None = None, params: dict | None = None):
    if name == "stacked":
        return Stacked(features, stack["parts"], stack["weights"])
    return MODELS[name](features, **(params or {})) if name in TUNABLE else MODELS[name](features)


def fit(model, X, y, w=None, goals=None):
    if isinstance(model, (PoissonGoals, Ensemble, Stacked)):  # DixonColes and the tree goal models are PoissonGoals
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
