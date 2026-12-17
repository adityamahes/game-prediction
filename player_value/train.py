"""Train the player value model: performance + profile -> market value.

    python -m player_value.train               # trains on the top-5 European leagues
    python -m player_value.train --leagues GB1  # Premier League only
    python -m player_value.train --synthetic

The target is log(market value at the end of the season), so the model cares
about percentage errors: being 5M off on a 10M player is as bad as 50M off
on a 100M one. The newest season with end-of-season values is held out as
the test set.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score

from common.data import MODELS_DIR, OUTPUTS_DIR, TOP5_LEAGUES
from common.models import BOOSTER_NAME, boosted_regressor, linear_regressor
from player_value.features import build_player_seasons, design_matrix

MIN_MINUTES = 270  # ignore players with almost no league minutes


def make_model(name: str):
    return linear_regressor() if name == "ridge_regression" else boosted_regressor()


def scores(y_log, pred_log) -> dict:
    y, p = np.expm1(y_log), np.expm1(pred_log)
    return dict(r2_log=r2_score(y_log, pred_log), mae_eur=mean_absolute_error(y, p),
                median_abs_pct_error=float(np.median(np.abs(p - y) / y)),
                within_25pct=float(np.mean(np.abs(p - y) / y <= 0.25)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leagues", default=",".join(TOP5_LEAGUES), help="comma-separated competition ids")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)
    synthetic = True if args.synthetic else None
    leagues = args.leagues.split(",")

    print("Building player-season table...")
    ps = build_player_seasons(leagues, synthetic)
    data = ps[(ps.minutes >= MIN_MINUTES) & ps.value_end_of_season.notna() & ps.age.notna()].copy()
    test_season = int(data.season.max())
    train, test = data[data.season < test_season], data[data.season == test_season]
    print(f"  {len(data)} player-seasons with a value | train {train.season.min()}-{test_season - 1} "
          f"({len(train)}) | test {test_season} ({len(test)})")

    X_train = design_matrix(train)
    cols = list(X_train.columns)
    X_test = design_matrix(test, cols)
    y_train, y_test = np.log1p(train.value_end_of_season), np.log1p(test.value_end_of_season)

    models = {"ridge_regression": linear_regressor(), BOOSTER_NAME: boosted_regressor()}
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = scores(y_test, model.predict(X_test))
    table = pd.DataFrame(results).T
    table["mae_eur"] = (table.mae_eur / 1e6).round(2).astype(str) + "M"
    print("\nTest season results:")
    print(table.round(3).to_string())

    best = max(results, key=lambda n: results[n]["r2_log"])
    imp = permutation_importance(models[best], X_test, y_test, n_repeats=5, random_state=0, n_jobs=1)
    importance = pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False)
    print(f"\nBest: {best}. What drives value most (permutation importance):")
    print(importance.head(10).round(3).to_string())

    final = make_model(best)
    final.fit(design_matrix(data, cols), np.log1p(data.value_end_of_season))
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    tag = "_synthetic" if synthetic else ""
    joblib.dump(dict(model=final, model_name=best, columns=cols, leagues=leagues,
                     trained_through_season=test_season, synthetic=bool(synthetic)),
                MODELS_DIR / f"player_value{tag}.joblib")
    with open(OUTPUTS_DIR / f"player_value_metrics{tag}.json", "w") as fh:
        json.dump(dict(best_model=best, test_season=test_season, results=results,
                       top_features=importance.head(15).round(4).to_dict()), fh, indent=2)
    print(f"Saved models/player_value{tag}.joblib")
    return results, best


if __name__ == "__main__":
    main()
