"""Baseline models, kept in their own module so saved models can be loaded anywhere."""
import numpy as np

from common.models import linear_classifier


class PriorModel:
    """Baseline: always predicts the training-set frequency of H / D / A."""

    def fit(self, X, y):
        self.p = np.bincount(y.astype(int), minlength=3) / len(y)
        return self

    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


class EloOnly:
    """Baseline: logistic regression on the Elo difference alone."""

    def fit(self, X, y):
        self.m = linear_classifier().fit(X[["elo_diff"]], y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X[["elo_diff"]])
