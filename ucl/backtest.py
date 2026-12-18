"""Find the most accurate setup with walk-forward backtests on past Champions League seasons.

    python -m ucl.backtest              # real data (run weekly by the learning workflow)
    python -m ucl.backtest --synthetic  # offline demo data

For each test season S, a model is trained only on seasons before S and
scored on every Champions League game of S, the way it would have been used
live. Results are pooled over the last ``--folds`` seasons (default 5).

Search, in order:
 1. Elo settings (K factor, home advantage, European weight, summer regression),
    tuned on European games *before* the first test season.
 2. Model x training scope x history length x recency weighting:
      models   elo_only, logistic, boosted_trees, poisson_goals, ensemble
      scope    ucl (Champions League only), euro (+ Europa / Conference League),
               euro_q (+ all qualifiers)
      history  last 5 or 10 seasons
      recency  equal weights, or weights halving every 3 seasons
 3. Feature ablation on the winner: drop each feature group to see what helps.
 4. Calibration (temperature + draw adjustment) fitted on the winner's
    out-of-sample predictions.
Writes state/backtest.json and state/model_config.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

from common.data import TOP5_LEAGUES
from ucl import features as F
from ucl import models as M
from ucl.config import BACKTEST, EUROPEAN, MODEL_CONFIG, OOF, STATE_DIR, UCL
from ucl.games import load_all_games

SCOPES = {"ucl": {"CL"}, "euro": {"CL", "EL", "UCOL", "USC"}, "euro_q": set(EUROPEAN),
          "euro_top5": {"CL", "EL", "UCOL", "USC", *TOP5_LEAGUES}}


def sample_weights(dates: pd.Series, ref: pd.Timestamp, half_life: float | None) -> np.ndarray | None:
    if not half_life:
        return None
    age = (ref - pd.to_datetime(dates)).dt.days.clip(lower=0) / 365.25
    return (0.5 ** (age / half_life)).values


def training_rows(feats: pd.DataFrame, scope: str, first_season: int, last_season: int) -> pd.DataFrame:
    rows = feats[feats.competition_id.isin(SCOPES[scope]) & feats.result.notna()]
    return rows[(rows.season >= first_season) & (rows.season <= last_season)]


def walk_forward(feats: pd.DataFrame, cfg: dict, test_seasons: list[int], features: list[str] | None = None):
    features = features or cfg.get("features") or F.FEATURES
    probs, ys, ids = [], [], []
    for s in test_seasons:
        train = training_rows(feats, cfg["scope"], s - cfg["lookback"], s - 1)
        test = feats[(feats.competition_id == UCL) & (feats.season == s) & feats.result.notna()]
        if len(train) < 100 or not len(test):
            continue
        w = sample_weights(train.date, pd.Timestamp(s, 7, 1), cfg["half_life"])
        model = M.make(cfg["model"], features, cfg.get("stack"), cfg.get("params"))
        M.fit(model, train, train.result.astype(int), w, goals=(train.home_club_goals, train.away_club_goals))
        probs.append(model.predict_proba(test))
        ys.append(test.result.astype(int).values)
        ids.append(test.game_id.values)
    if not probs:
        return None, None, None
    return np.vstack(probs), np.concatenate(ys), np.concatenate(ids)


def tune_elo(games: pd.DataFrame, synthetic, before: pd.Timestamp, verbose=True) -> dict:
    """Coordinate search over Elo settings, scored by Brier on European games before ``before``."""
    hist = games[games.date < before]
    grid = {"k": [14, 20, 28], "home_adv": [40, 55, 75], "k_euro": [1.0, 1.25, 1.6], "regress": [0.1, 0.2, 0.33],
            "new_offset": [-60, -120, -180]}
    best = dict(F.DEFAULT_ELO)
    best_score = F.run(hist, best, synthetic, collect=False)
    for _ in range(2):
        for key, values in grid.items():
            for v in values:
                if v == best[key]:
                    continue
                trial = {**best, key: v}
                score = F.run(hist, trial, synthetic, collect=False)
                if score < best_score - 1e-6:
                    best, best_score = trial, score
    if verbose:
        print(f"  Elo tuned: {', '.join(f'{k}={v:g}' for k, v in best.items())} (Brier {best_score:.4f})")
    return best


def main(argv=None, games: pd.DataFrame | None = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--folds", type=int, default=5, help="number of past seasons to test on")
    ap.add_argument("--quick", action="store_true", help="smaller search (for tests)")
    ap.add_argument("--no-refresh", action="store_true", help="don't fetch the live feed first")
    args = ap.parse_args(argv)
    synthetic = True if args.synthetic else None
    t0 = time.time()

    if games is None:
        games, _ = load_all_games(synthetic, refresh=not (args.no_refresh or synthetic))
    cl = games[(games.competition_id == UCL) & (games.status == "post")]
    counts = cl.groupby("season").size()
    latest = cl.date.max()
    current = latest.year if latest.month >= 7 else latest.year - 1
    complete = [s for s, n in counts.items() if s < current and n >= 100]
    test_seasons = sorted(complete)[-args.folds:]
    print(f"Walk-forward test seasons: {test_seasons} ({int(counts[test_seasons].sum())} Champions League games)")

    elo = tune_elo(games, synthetic, pd.Timestamp(test_seasons[0] - 2, 7, 1))
    feats, _ = F.build(games, elo, synthetic)

    stage1_seasons = sorted(complete)[-(args.folds + 2):]  # two extra seasons to learn blend weights from
    models = list(M.MODELS)
    if args.quick:
        models = ["elo_only", "logistic", "ordered_logit", "dixon_coles", "knn"]
    base_cfg = dict(scope="euro", lookback=10, half_life=None)
    in_test = lambda ids: np.isin(ids, feats[feats.season.isin(test_seasons)].game_id.values)

    def run_stage1(features):
        oof, rows = {}, []
        for name in models:
            p, y, ids = walk_forward(feats, {**base_cfg, "model": name}, stage1_seasons, features)
            if p is None:
                continue
            oof[name] = (p, y, ids)
            m = in_test(ids)
            rows.append({**base_cfg, "model": name, "stage": 1, **M.metrics(p[m], y[m])})
        return oof, rows

    # ---- stage 1: every model, same setup
    print(f"\nStage 1: {len(models)} models, scope=euro, last 10 seasons")
    oof, results = run_stage1(F.FEATURES)
    stage1 = pd.DataFrame(results).sort_values("log_loss")
    print(stage1[["model", "accuracy", "log_loss", "rps"]].round(4).to_string(index=False))
    base = stage1[stage1.model == "elo_only"].iloc[0]
    singles = stage1[~stage1.model.isin(["elo_only"])]
    best_single = singles.iloc[0].model

    # ---- feature ablation on the best single model
    ablation = {}
    if best_single:
        cfg = {**base_cfg, "model": best_single}
        p_full, y_full, ids_full = walk_forward(feats, cfg, test_seasons)
        full = M.metrics(p_full, y_full)["log_loss"]
        for group, cols in F.FEATURE_GROUPS.items():
            keep = [f for f in F.FEATURES if f not in cols]
            p, y, _ = walk_forward(feats, cfg, test_seasons, keep)
            ablation[group] = round(M.metrics(p, y)["log_loss"] - full, 5)  # > 0: the group helps
        print(f"\nLog loss change when a feature group is removed from {best_single} (positive = it helps):")
        print("  " + ", ".join(f"{k} {v:+.4f}" for k, v in sorted(ablation.items(), key=lambda kv: -kv[1])))
    harmful = [g for g, d in ablation.items() if d < -0.002 and g not in F.REQUIRED_GROUPS]
    features = [f for f in F.FEATURES if not any(f in F.FEATURE_GROUPS[g] for g in harmful)]
    if harmful:  # rerun stage 1 without the harmful groups so everything below uses the same features
        oof, results = run_stage1(features)

    # ---- stacked ensemble: blend weights for season S learned only from predictions for seasons before S
    season_of = feats.set_index("game_id").season
    parts = [n for n in oof if n not in ("elo_only", "ensemble")]
    ids0 = oof[parts[0]][2]
    P = {n: pd.DataFrame(oof[n][0], index=oof[n][2]).loc[ids0].values for n in parts}
    y0 = oof[parts[0]][1]
    seasons0 = season_of.loc[ids0].values
    blended = np.zeros((len(ids0), 3))
    for s in test_seasons:
        prior, cur = seasons0 < s, seasons0 == s
        wts = (M.blend_weights([P[n][prior] for n in parts], y0[prior]) if prior.sum() >= 100
               else np.ones(len(parts)) / len(parts))
        blended[cur] = np.tensordot(wts, np.stack([P[n][cur] for n in parts]), axes=1)
    final_w = M.blend_weights([P[n] for n in parts], y0)
    m = in_test(ids0)
    stack = dict(parts=parts, weights=[round(float(x), 4) for x in final_w])
    results.append({**base_cfg, "model": "stacked", "stage": 1, **M.metrics(blended[m], y0[m])})
    print("\nStacked blend weights (learned on all backtest seasons, for live use): "
          + ", ".join(f"{n} {w:.2f}" for n, w in zip(parts, final_w) if w >= 0.01))

    # ---- stage 2: search scope / history / recency for the 3 best single models
    top = [n for n in pd.DataFrame(results).query("model not in ['elo_only', 'stacked']")
           .sort_values("log_loss").model.head(2 if args.quick else 3)]
    grid = dict(scope=list(SCOPES), lookback=[5, 10], half_life=[None, 3.0])
    if args.quick:
        grid = dict(scope=["ucl", "euro"], lookback=[5], half_life=[None, 3.0])
    print(f"\nStage 2: tuning scope / history / recency for {', '.join(top)}")
    for name in top:
        for combo in itertools.product(*grid.values()):
            cfg = {**dict(zip(grid.keys(), combo)), "model": name}
            if cfg["scope"] == "euro" and cfg["lookback"] == 10 and cfg["half_life"] is None:
                continue
            p, y, _ = walk_forward(feats, cfg, test_seasons, features)
            if p is not None:
                results.append({**cfg, "stage": 2, **M.metrics(p, y)})

    table = pd.DataFrame(results).sort_values("log_loss")
    print(f"\nBest setups out of {len(table)} (pooled over {int(table.n.iloc[0])} games):")
    print(table.head(12)[["model", "scope", "lookback", "half_life", "accuracy", "log_loss", "rps"]].round(4)
          .to_string(index=False))
    best = table.iloc[0][["model", "scope", "lookback", "half_life"]].to_dict()
    best["half_life"] = None if pd.isna(best["half_life"]) else float(best["half_life"])
    best["lookback"] = int(best["lookback"])
    best["features"] = features
    if best["model"] == "stacked":
        best["stack"] = stack

    if best["model"] == "stacked":  # honest numbers: each season blended with weights from earlier seasons only
        p, y, ids = blended[m], y0[m], ids0[m]
    else:
        p, y, ids = walk_forward(feats, best, test_seasons)
    final = M.metrics(p, y)
    cal = M.fit_calibration(p, y)
    print(f"\nChosen: {best['model']}, scope={best['scope']}, last {best['lookback']} seasons, "
          f"half-life={best['half_life']}, dropped groups={harmful or 'none'}")
    print(f"  accuracy {final['accuracy']:.1%}  log loss {final['log_loss']:.4f}  RPS {final['rps']:.4f}  "
          f"(Elo-only: {base['accuracy']:.1%} / {base['log_loss']:.4f})")
    print(f"  calibration: temperature {cal['temperature']}, draw shift {cal['draw_shift']:+.3f} "
          f"(log loss {cal['log_loss_before']} -> {cal['log_loss_after']})")

    by_season = {}
    for s in test_seasons:
        mask = np.isin(ids, feats[(feats.season == s)].game_id.values)
        if mask.any():
            by_season[int(s)] = {k: round(v, 4) for k, v in M.metrics(p[mask], y[mask]).items()}

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    oof = feats.set_index("game_id").loc[ids, ["date"]].reset_index()
    oof[["raw_home", "raw_draw", "raw_away"]] = p
    oof["result"] = y
    oof.to_csv(OOF, index=False)
    config = dict(elo=elo, **best, calibration=cal, backtest_metrics=final, tuned_at=pd.Timestamp.now().isoformat(),
                  test_seasons=test_seasons)
    MODEL_CONFIG.write_text(json.dumps(config, indent=1, default=float))
    BACKTEST.write_text(json.dumps(dict(results=table.round(5).to_dict("records"), ablation=ablation, chosen=best,
                                        stage1=stage1.round(5).to_dict("records"), stack=stack,
                                        by_season=by_season, elo_only={k: (round(v, 5) if isinstance(v, float) else v) for k, v in base.to_dict().items()},
                                        seconds=round(time.time() - t0)), indent=1, default=float))
    print(f"Saved {MODEL_CONFIG.name} and {BACKTEST.name} ({time.time() - t0:.0f}s)")
    return config, table


if __name__ == "__main__":
    main()
