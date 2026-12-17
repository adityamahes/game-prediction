"""Model factories. Uses XGBoost when it is installed, otherwise scikit-learn's
HistGradientBoosting (same family of model: gradient-boosted trees)."""
from __future__ import annotations

import warnings

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost  # noqa: F401

    HAS_XGB = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_XGB = False

BOOSTER_NAME = "xgboost" if HAS_XGB else "hist_gradient_boosting"


warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*did not converge.*")


def linear_classifier(C: float = 0.3):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def boosted_classifier(seed: int = 0):
    if HAS_XGB:
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=300, max_depth=2, learning_rate=0.02, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
                             objective="multi:softprob", eval_metric="mlogloss", random_state=seed)
    return HistGradientBoostingClassifier(learning_rate=0.02, max_iter=250, max_depth=2, min_samples_leaf=80,
                                          l2_regularization=5.0, random_state=seed)


def linear_regressor(alpha: float = 1.0):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))


def boosted_regressor(seed: int = 0):
    if HAS_XGB:
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=800, max_depth=5, learning_rate=0.03, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=3, random_state=seed)
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=600, max_depth=6, min_samples_leaf=20,
                                         l2_regularization=1.0, random_state=seed)
