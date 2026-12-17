"""Transfer market predictions for players at Champions League clubs.

    python -m transfer_market              # real data (run weekly by the learning workflow)
    python -m transfer_market --synthetic

Two models, both trained on every 1 January / 1 July snapshot since 2014:
  value   where will this player's market value be in 12 months?
  move    how likely is he to change clubs in the next 12 months?
They are backtested on the most recent snapshot whose 12-month outcome is
known (trained only on snapshots whose outcome was known by then).

Every run logs its forecasts in state/transfers/forecast_log.csv; once the
data covers the 12 months after a forecast, it is scored against what really
happened, and the models are refit with the new outcomes included.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

from common.data import load
from common.models import HAS_XGB
from transfer_market.features import HORIZON_DAYS, design, snapshot, snapshot_dates
from ucl.config import STATE_DIR

OUT = STATE_DIR / "transfers"


def value_model():
    if HAS_XGB:
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=20, random_state=0)
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=300, max_depth=5, learning_rate=0.05, min_samples_leaf=50)


def move_model():
    if HAS_XGB:
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=20, random_state=0, eval_metric="logloss")
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=250, max_depth=4, learning_rate=0.05, min_samples_leaf=50)


def eur(v) -> str:
    return "-" if pd.isna(v) else (f"€{v / 1e6:.1f}m" if v >= 1e6 else f"€{v / 1e3:.0f}k")


def current_ucl_clubs(synthetic) -> tuple[set[int], dict]:
    from ucl.games import club_names, load_all_games

    games, tmap = load_all_games(synthetic, refresh=False, verbose=False)
    cl = games[games.competition_id == "CL"]
    cur = cl[cl.season == cl.season.max()]
    return set(cur.home_club_id) | set(cur.away_club_id), club_names(synthetic, tmap)


def score_log(log: pd.DataFrame, data_date: pd.Timestamp, synthetic) -> dict | None:
    due = log[pd.to_datetime(log.snapshot) + pd.Timedelta(days=HORIZON_DAYS) <= data_date]
    if not len(due):
        return None
    rows = []
    for d, grp in due.groupby("snapshot"):
        truth = snapshot(pd.Timestamp(d), synthetic, min_value=0).set_index("player_id")
        g = grp.join(truth[["target_change", "moved"]], on="player_id").dropna(subset=["target_change"])
        rows.append(g)
    g = pd.concat(rows) if rows else pd.DataFrame()
    if not len(g):
        return None
    res = dict(n=int(len(g)), value_mae=float(mean_absolute_error(g.target_change, g.pred_change)),
               naive_mae=float(g.target_change.abs().mean()),
               direction=float((np.sign(g.pred_change) == np.sign(g.target_change)).mean()))
    if g.moved.nunique() == 2:
        res["move_auc"] = float(roc_auc_score(g.moved, g.p_move))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--first-year", type=int, default=2014)
    ap.add_argument("--min-value", type=float, default=500_000)
    args = ap.parse_args(argv)
    synthetic = True if args.synthetic else None
    OUT.mkdir(parents=True, exist_ok=True)

    vals = load("player_valuations", synthetic)
    data_date = vals.date.max().normalize()
    first = max(args.first_year, vals.date.min().year + 1)
    dates = [d for d in snapshot_dates(first, data_date) if d + pd.Timedelta(days=HORIZON_DAYS) <= data_date]
    print(f"Transfer market: data to {data_date.date()}, {len(dates)} historical snapshots")
    snaps = pd.concat([snapshot(d, synthetic, args.min_value) for d in dates], ignore_index=True)
    test_date = max(dates)
    train = snaps[snaps.snapshot + pd.Timedelta(days=HORIZON_DAYS) <= test_date]
    test = snaps[snaps.snapshot == test_date]
    cols = list(design(snaps).columns)

    # ---- value forecast
    tr_v, te_v = train.dropna(subset=["target_change"]), test.dropna(subset=["target_change"])
    vm = value_model().fit(design(tr_v, cols), tr_v.target_change)
    pred = vm.predict(design(te_v, cols))
    age_mean = tr_v.groupby(tr_v.age.round()).target_change.mean()
    base = te_v.age.round().map(age_mean).fillna(0).values
    big = te_v.target_change.abs() > 0.05
    value_metrics = dict(
        n=int(len(te_v)), mae_log=float(mean_absolute_error(te_v.target_change, pred)),
        mae_no_change=float(te_v.target_change.abs().mean()),
        mae_age_baseline=float(mean_absolute_error(te_v.target_change, base)),
        direction_accuracy=float((np.sign(pred[big]) == np.sign(te_v.target_change[big])).mean()),
        median_abs_pct_error=float(np.median(np.abs(np.exp(pred - te_v.target_change) - 1))))
    # ---- move probability
    mm = move_model().fit(design(train, cols), train.moved)
    pm = mm.predict_proba(design(test, cols))[:, 1]
    top = np.argsort(-pm)[: max(1, len(pm) // 10)]
    move_metrics = dict(n=int(len(test)), base_rate=float(test.moved.mean()),
                        auc=float(roc_auc_score(test.moved, pm)) if test.moved.nunique() == 2 else None,
                        top10pct_hit_rate=float(test.moved.values[top].mean()))
    print(f"  backtest on {test_date.date()} -> +12 months ({value_metrics['n']} players):")
    print(f"    value: typical error {value_metrics['median_abs_pct_error']:.0%}; mean abs log error "
          f"{value_metrics['mae_log']:.3f} vs {value_metrics['mae_no_change']:.3f} assuming no change, "
          f"{value_metrics['mae_age_baseline']:.3f} age-only; direction right {value_metrics['direction_accuracy']:.0%}")
    print(f"    moves: AUC {move_metrics['auc']}, top 10% most likely moved {move_metrics['top10pct_hit_rate']:.0%} "
          f"(base rate {move_metrics['base_rate']:.0%})")

    # ---- refit on everything with known outcomes, forecast from today's data
    allv = snaps.dropna(subset=["target_change"])
    vm = value_model().fit(design(allv, cols), allv.target_change)
    mm = move_model().fit(design(snaps, cols), snaps.moved)
    now = snapshot(data_date, synthetic, args.min_value, with_targets=False)
    now["pred_change"] = vm.predict(design(now, cols))
    now["p_move"] = mm.predict_proba(design(now, cols))[:, 1]
    now["pred_value"] = now.value * np.exp(now.pred_change)

    ucl_clubs, names = current_ucl_clubs(synthetic)
    fc = now[now.club_id.isin(ucl_clubs)].copy()
    fc["club"] = fc.club_id.map(names)
    keep = ["player_id", "name", "club", "position", "age", "value", "pred_value", "pred_change", "p_move",
            "minutes_12m", "ga_p90_12m", "snapshot"]
    fc = fc[keep].sort_values("pred_change", ascending=False)
    fc.assign(pred_change=fc.pred_change.round(4), p_move=fc.p_move.round(4), age=fc.age.round(1)).to_csv(OUT / "value_forecast.csv", index=False)

    log_path = OUT / "forecast_log.csv"
    log = pd.read_csv(log_path, parse_dates=["snapshot"]) if log_path.exists() else pd.DataFrame(columns=keep)
    if not (log.snapshot == data_date).any():
        log = pd.concat([log, fc[keep]], ignore_index=True)
        log.to_csv(log_path, index=False)
    past = score_log(log, data_date, synthetic)

    importance = None
    if hasattr(vm, "feature_importances_"):
        importance = pd.Series(vm.feature_importances_, index=cols).sort_values(ascending=False).head(8).round(3).to_dict()
    (OUT / "metrics.json").write_text(json.dumps(dict(data_date=str(data_date.date()), backtest_snapshot=str(test_date.date()),
                                                      value=value_metrics, move=move_metrics, past_forecasts=past,
                                                      value_drivers=importance), indent=1))
    write_report(fc, data_date, value_metrics, move_metrics, past)
    print(f"  forecasts for {len(fc)} players at {len(ucl_clubs)} Champions League clubs -> state/transfers/")
    return dict(value=value_metrics, move=move_metrics, forecast=fc)


def write_report(fc, data_date, vm, mm, past):
    show = lambda df: ["| Player | Club | Age | Value now | In 12 months | Change | Move chance |", "|---|---|---|---|---|---|---|"] + [
        f"| {r.name} | {r.club} | {r.age:.0f} | {eur(r.value)} | {eur(r.pred_value)} | {np.exp(r.pred_change) - 1:+.0%} | {r.p_move:.0%} |"
        for r in df.itertuples()]
    big = fc[fc.value >= 5e6]
    L = ["# Transfer market forecasts (Champions League clubs)", "",
         f"_Based on Transfermarkt data up to {data_date:%d %b %Y}; forecasts look 12 months ahead from then._", "",
         f"Backtest: value forecasts are off by {vm['median_abs_pct_error']:.0%} for a typical player "
         f"(mean abs log error {vm['mae_log']:.3f} vs {vm['mae_no_change']:.3f} for 'no change'), and get the direction "
         f"right {vm['direction_accuracy']:.0%} of the time. Of the 10% of players rated most likely to move, "
         f"{mm['top10pct_hit_rate']:.0%} did (base rate {mm['base_rate']:.0%}, AUC {mm['auc']:.2f}).", ""]
    if past:
        L += [f"Past live forecasts scored so far: {past['n']} players, direction right {past['direction']:.0%}"
              + (f", move AUC {past['move_auc']:.2f}" if past.get("move_auc") else "") + ".", ""]
    L += ["## Biggest predicted risers (€5m+)", ""] + show(big.head(15))
    L += ["", "## Biggest predicted fallers (€5m+)", ""] + show(big.tail(15).iloc[::-1])
    L += ["", "## Most likely to move (€10m+)", ""] + show(fc[fc.value >= 1e7].sort_values("p_move", ascending=False).head(15))
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
