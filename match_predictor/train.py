"""Train and evaluate the match outcome predictor.

    python -m match_predictor.train              # real Premier League data
    python -m match_predictor.train --synthetic  # offline demo data

Evaluation is strictly chronological: models are picked on the season before
the test season and scored on the most recent complete season, which none of
them saw in training. The chosen model is then refit on everything (including
the current season so far) and saved for ``match_predictor.predict``.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from common.data import MODELS_DIR, OUTPUTS_DIR, PREMIER_LEAGUE
from common.models import BOOSTER_NAME, boosted_classifier, linear_classifier
from match_predictor.features import FEATURES, RESULT_LABELS, build_features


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


def candidate_models():
    return {
        "baseline_prior": PriorModel,
        "elo_only": EloOnly,
        "logistic_regression": linear_classifier,
        BOOSTER_NAME: boosted_classifier,
    }


def rps(y: np.ndarray, proba: np.ndarray) -> float:
    """Ranked probability score: the standard metric for ordered H/D/A forecasts (lower is better)."""
    onehot = np.eye(3)[y.astype(int)]
    cum = np.cumsum(proba, axis=1)[:, :2] - np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.sum(cum ** 2, axis=1) / 2))


def evaluate(model, X, y) -> dict:
    p = np.clip(model.predict_proba(X), 1e-6, 1)
    p = p / p.sum(axis=1, keepdims=True)
    return dict(accuracy=accuracy_score(y, p.argmax(1)), log_loss=log_loss(y, p, labels=[0, 1, 2]),
                rps=rps(y, p), predicted_draw_share=float((p.argmax(1) == 1).mean()))


def pick_test_season(df: pd.DataFrame) -> int:
    counts = df[df.result.notna()].groupby("season").size()
    full = counts[counts >= 0.9 * counts.max()]
    return int(full.index.max())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", default=PREMIER_LEAGUE, help="Transfermarkt competition id (GB1 = Premier League)")
    ap.add_argument("--synthetic", action="store_true", help="use generated offline data")
    ap.add_argument("--test-season", type=int, help="season to hold out (start year, e.g. 2025 for 2025/26)")
    args = ap.parse_args(argv)
    synthetic = True if args.synthetic else None

    print("Building features...")
    df = build_features(league=args.league, synthetic=synthetic)
    played = df[df.result.notna()].copy()
    first = played.season.min()
    test_season = args.test_season or pick_test_season(played)
    val_season = test_season - 1
    train = played[(played.season > first) & (played.season < val_season)]  # first season = Elo warm-up
    val = played[played.season == val_season]
    test = played[played.season == test_season]
    print(f"  {len(played)} played matches | train {train.season.min()}-{val_season - 1} ({len(train)}) "
          f"| validate {val_season} ({len(val)}) | test {test_season} ({len(test)})")
    if min(len(train), len(val), len(test)) == 0:
        raise SystemExit("Not enough seasons of data for a train/validate/test split.")

    results = {}
    for name, factory in candidate_models().items():
        m_val = factory().fit(train[FEATURES], train.result.astype(int))
        val_scores = evaluate(m_val, val[FEATURES], val.result.astype(int))
        trval = pd.concat([train, val])
        m_test = factory().fit(trval[FEATURES], trval.result.astype(int))
        test_scores = evaluate(m_test, test[FEATURES], test.result.astype(int))
        results[name] = dict(validation=val_scores, test=test_scores)

    table = pd.DataFrame({n: {f"val_{k}": v for k, v in r["validation"].items()}
                          | {f"test_{k}": v for k, v in r["test"].items()} for n, r in results.items()}).T
    cols = ["val_log_loss", "test_accuracy", "test_log_loss", "test_rps", "test_predicted_draw_share"]
    print("\nModel comparison (lower log loss / RPS is better):")
    print(table[cols].round(4).to_string())

    best = min((n for n in results if n != "baseline_prior"), key=lambda n: results[n]["validation"]["log_loss"])
    print(f"\nBest on validation: {best}  ->  test accuracy {results[best]['test']['accuracy']:.1%}, "
          f"home-win baseline {(test.result == 0).mean():.1%}")

    final = candidate_models()[best]().fit(played[played.season > first][FEATURES],
                                           played[played.season > first].result.astype(int))
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    tag = "_synthetic" if synthetic else ""
    joblib.dump(dict(model=final, model_name=best, features=FEATURES, league=args.league, labels=RESULT_LABELS,
                     trained_through=str(played.date.max().date()), synthetic=bool(synthetic)),
                MODELS_DIR / f"match_predictor{tag}.joblib")
    with open(OUTPUTS_DIR / f"match_predictor_metrics{tag}.json", "w") as fh:
        json.dump(dict(best_model=best, test_season=test_season, results=results), fh, indent=2)
    print(f"Saved models/match_predictor{tag}.joblib")
    return results, best


if __name__ == "__main__":
    main()
