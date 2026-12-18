"""Domestic leagues (Premier League, La Liga) on the same engine as the Champions League.

    python -m ucl.leagues            # predict + simulate (also run at the end of every learning run)
    python -m ucl.leagues --tune     # walk-forward backtests to pick each league's model (weekly)
    python -m ucl.leagues --synthetic

The Elo and pi-ratings are the global ones (every club, every competition), so
a Premier League side's European results also move its domestic rating. Each
league gets its own model, chosen by backtesting on its own last seasons, and
its own ledger: every prediction is logged before kickoff and scored after.

Writes state/leagues/<competition>/{model_config.json, predictions.csv,
ledger.csv, table_simulation.csv, table.csv}.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common.data import TOP5_LEAGUES
from ucl import features as F
from ucl import models as M
from ucl.backtest import sample_weights
from ucl.config import STATE_DIR

LEAGUES = {
    "GB1": dict(key="premier-league", name="Premier League", slug="eng.1", europe=4, relegated=3),
    "ES1": dict(key="la-liga", name="La Liga", slug="esp.1", europe=4, relegated=3),
}
# The Champions League features that mean nothing in a league game (stage, European record) are left out
LEAGUE_FEATURES = [f for g in ("elo", "form", "squad_value", "fatigue", "pi", "league", "team_sheet", "h2h", "lineup")
                   for f in F.FEATURE_GROUPS[g]]
CANDIDATES = ["elo_only", "logistic", "poisson_goals", "dixon_coles", "boosted_trees", "ensemble"]
DEFAULT = dict(model="poisson_goals", lookback=8, half_life=None, features=LEAGUE_FEATURES, calibration=None)
LEDGER_COLS = ["game_id", "date", "kickoff", "round", "home_club_id", "away_club_id", "home", "away",
               "p_home", "p_draw", "p_away", "raw_home", "raw_draw", "raw_away", "elo_home", "elo_draw", "elo_away",
               "xg_home", "xg_away", "model", "first_predicted_at", "predicted_at", "status",
               "home_goals", "away_goals", "result", "correct", "log_loss", "elo_log_loss"]


def league_dir(comp: str):
    d = STATE_DIR / "leagues" / comp
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_config(comp: str) -> dict | None:
    p = league_dir(comp) / "model_config.json"
    return {**DEFAULT, **json.loads(p.read_text())} if p.exists() else None


def season_now(feats: pd.DataFrame, comp: str) -> int:
    return int(feats[feats.competition_id == comp].season.max())


def complete_seasons(feats: pd.DataFrame, comp: str) -> list[int]:
    lg = feats[(feats.competition_id == comp) & feats.result.notna()]
    counts = lg.groupby("season").size()
    cur = season_now(feats, comp)
    return [int(s) for s, n in counts.items() if s < cur and n >= 300]


def _train(feats, comp, cfg, end: pd.Timestamp, start_season: int):
    comps = set(TOP5_LEAGUES) if cfg.get("scope") == "top5" else {comp}  # top5: pooled across the big leagues
    rows = feats[feats.competition_id.isin(comps) & feats.result.notna() & (feats.date < end)
                 & (feats.season >= start_season)]
    w = sample_weights(rows.date, end, cfg.get("half_life"))
    goals = (rows.home_club_goals, rows.away_club_goals)
    model = M.make(cfg["model"], cfg["features"], params=cfg.get("params"))
    M.fit(model, rows, rows.result.astype(int), w, goals=goals)
    elo = M.EloLogit().fit(rows, rows.result.astype(int), w)
    gm = model if hasattr(model, "expected_goals") else M.fit(M.PoissonGoals(cfg["features"]), rows,
                                                               rows.result.astype(int), w, goals=goals)
    return model, elo, gm, len(rows)


# ------------------------------------------------------------------ tuning
def tune(feats: pd.DataFrame, comp: str, folds: int = 3, models=None, verbose: bool = True) -> dict:
    """Walk-forward: for each of the last ``folds`` finished seasons, train on the seasons before it
    and predict all of it. Picks the model x history x recency with the lowest log loss."""
    seasons = complete_seasons(feats, comp)[-folds:]
    if not seasons:
        raise ValueError(f"no complete {comp} seasons to backtest on")
    grid = [(m, lb, hl) for m in (models or CANDIDATES) for lb, hl in ((8, None), (5, None), (8, 3.0))]
    results, oof = [], {}
    for name, lookback, half_life in grid:
        if name == "elo_only" and (lookback, half_life) != (8, None):
            continue
        cfg = dict(DEFAULT, model=name, lookback=lookback, half_life=half_life)
        P, Y, D = [], [], []
        for s in seasons:
            test = feats[(feats.competition_id == comp) & (feats.season == s) & feats.result.notna()]
            model, *_ = _train(feats, comp, cfg, pd.Timestamp(s, 7, 1), s - lookback)
            P.append(model.predict_proba(test)); Y.append(test.result.astype(int).values); D.append(test.date.values)
        p, y = np.vstack(P), np.concatenate(Y)
        results.append(dict(model=name, lookback=lookback, half_life=half_life, **M.metrics(p, y)))
        oof[(name, lookback, half_life)] = (p, y, np.concatenate(D))
    table = pd.DataFrame(results).sort_values("log_loss")
    best = table.iloc[0]
    p, y, d = oof[(best.model, best.lookback, best.half_life if best.half_life == best.half_life else None)]
    cal = M.fit_calibration(p, y)
    cfg = dict(DEFAULT, model=best.model, lookback=int(best.lookback),
               half_life=None if pd.isna(best.half_life) else float(best.half_life), calibration=cal,
               test_seasons=seasons, backtest_metrics={k: float(best[k]) for k in ("n", "accuracy", "log_loss", "rps")},
               backtest=table.round(4).replace({np.nan: None}).to_dict("records"),
               tuned_at=datetime.now(timezone.utc).isoformat(timespec="minutes"))
    # what each group of inputs adds to the chosen model (> 0: it helps)
    def loss(features):
        c = dict(cfg, features=features)
        P, Y = [], []
        for s_ in seasons:
            test = feats[(feats.competition_id == comp) & (feats.season == s_) & feats.result.notna()]
            m, *_ = _train(feats, comp, c, pd.Timestamp(s_, 7, 1), s_ - c["lookback"])
            P.append(m.predict_proba(test)); Y.append(test.result.astype(int).values)
        return M.metrics(np.vstack(P), np.concatenate(Y))["log_loss"]
    full = float(best.log_loss)
    abl = {}
    for g in ("league", "team_sheet", "h2h", "lineup", "form"):
        abl[g] = round(loss([f for f in LEAGUE_FEATURES if f not in F.FEATURE_GROUPS[g]]) - full, 5)
    old = [f for g in ("elo", "form", "squad_value", "fatigue", "pi") for f in F.FEATURE_GROUPS[g]]
    abl["all new inputs"] = round(loss(old) - full, 5)
    cfg["ablation"] = abl
    (league_dir(comp) / "model_config.json").write_text(json.dumps(cfg, indent=1, default=float))
    if verbose:
        print(f"  {LEAGUES[comp]['name']}: tested on {seasons} ({int(best.n)} games)")
        print(table[["model", "lookback", "half_life", "accuracy", "log_loss", "rps"]].head(8).round(4).to_string(index=False))
        print("  inputs (log loss saved by each group, > 0 helps): " + ", ".join(f"{k} {v:+.4f}" for k, v in abl.items()))
    return cfg


# ------------------------------------------------------------------ ledger
def _predict(rows, model, elo, gm, cal, names, cfg, when: str):
    raw = model.predict_proba(rows)
    p = M.apply_calibration(raw, cal)
    pe = elo.predict_proba(rows)
    lh, la = gm.expected_goals(rows)
    return pd.DataFrame(dict(
        game_id=rows.game_id.values, date=rows.date.values, round=rows["round"].values,
        home_club_id=rows.home_club_id.values, away_club_id=rows.away_club_id.values,
        home=rows.home_club_id.map(names).values, away=rows.away_club_id.map(names).values,
        p_home=p[:, 0], p_draw=p[:, 1], p_away=p[:, 2], raw_home=raw[:, 0], raw_draw=raw[:, 1], raw_away=raw[:, 2],
        elo_home=pe[:, 0], elo_draw=pe[:, 1], elo_away=pe[:, 2], xg_home=lh, xg_away=la,
        model=cfg["model"], predicted_at=when, status="open"))


def blocks(dates) -> list[pd.Timestamp]:
    """Start dates of match weeks (games less than 3 days apart belong together)."""
    out = []
    for d in sorted(pd.to_datetime(pd.Series(dates).unique())):
        if not out or (d - out[-1]).days > 3:  # at most four days per block, so the model is refit at least weekly
            out.append(d)
    return out


def backfill(feats, comp, cfg, names, ledger, season) -> pd.DataFrame:
    """Replay this season's finished league games as if live, one match week at a time."""
    done = feats[(feats.competition_id == comp) & (feats.season == season) & feats.result.notna()
                 & ~feats.game_id.isin(ledger.game_id)]
    rows = []
    starts = blocks(done.date)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else pd.Timestamp.max
        todo = done[(done.date >= start) & (done.date < end)]
        model, elo, gm, _ = _train(feats, comp, cfg, start, season - cfg["lookback"])
        when = (start - pd.Timedelta(days=1)).isoformat()
        r = _predict(todo, model, elo, gm, cfg.get("calibration"), names, cfg, when)
        rows.append(r.assign(model=cfg["model"] + " (backfilled)", first_predicted_at=when))
    if rows:
        ledger = pd.concat([ledger, *rows], ignore_index=True)
        print(f"  {LEAGUES[comp]['name']}: backfilled {sum(map(len, rows))} predictions over {len(rows)} match weeks")
    return ledger


def score(ledger, feats):
    done = feats[feats.result.notna()].set_index("game_id")
    open_ = ledger.status.eq("open") & ledger.game_id.isin(done.index)
    for i in ledger.index[open_]:
        g = done.loc[ledger.at[i, "game_id"]]
        y = int(g.result)
        p = ledger.loc[i, ["p_home", "p_draw", "p_away"]].astype(float).values
        pe = ledger.loc[i, ["elo_home", "elo_draw", "elo_away"]].astype(float).values
        ledger.loc[i, ["home_goals", "away_goals", "result", "status"]] = [g.home_club_goals, g.away_club_goals, y, "scored"]
        ledger.at[i, "correct"] = float(np.argmax(p) == y)
        ledger.at[i, "log_loss"] = float(-np.log(max(p[y], 1e-9)))
        ledger.at[i, "elo_log_loss"] = float(-np.log(max(pe[y], 1e-9)))
    return ledger, int(open_.sum())


# ------------------------------------------------------------------ table + simulation
def table(feats, comp, season, names) -> pd.DataFrame:
    lg = feats[(feats.competition_id == comp) & (feats.season == season)]
    clubs = sorted(set(lg.home_club_id) | set(lg.away_club_id))
    t = pd.DataFrame(0, index=clubs, columns=["played", "won", "drawn", "lost", "gf", "ga", "points"])
    for r in lg[lg.result.notna()].itertuples():
        for c, f, a in ((r.home_club_id, r.home_club_goals, r.away_club_goals), (r.away_club_id, r.away_club_goals, r.home_club_goals)):
            t.loc[c, ["played", "gf", "ga"]] += [1, f, a]
            t.loc[c, "won" if f > a else "drawn" if f == a else "lost"] += 1
            t.loc[c, "points"] += 3 if f > a else 1 if f == a else 0
    t["gd"] = t.gf - t.ga
    t = t.sort_values(["points", "gd", "gf"], ascending=False)
    t.insert(0, "club", t.index.map(names))
    t.index.name = "club_id"
    return t.reset_index()


def simulate(feats, comp, season, gm, names, tab, n=5000, seed=0) -> pd.DataFrame:
    """Play the remaining fixtures n times with Poisson goals around the model's expected goals."""
    rng = np.random.default_rng(seed)
    info = LEAGUES[comp]
    clubs = list(tab.club_id)
    idx = {c: i for i, c in enumerate(clubs)}
    T = len(clubs)
    pts = np.tile(tab.points.values.astype(float), (n, 1))
    gd = np.tile(tab.gd.values.astype(float), (n, 1))
    gf = np.tile(tab.gf.values.astype(float), (n, 1))
    rem = feats[(feats.competition_id == comp) & (feats.season == season) & feats.result.isna()]
    if len(rem):
        lh, la = gm.expected_goals(rem)
        for (h, a), x, y in zip(rem[["home_club_id", "away_club_id"]].itertuples(index=False), lh, la):
            gh, ga = rng.poisson(max(x, 0.05), n), rng.poisson(max(y, 0.05), n)
            i, j = idx[h], idx[a]
            pts[:, i] += 3 * (gh > ga) + (gh == ga); pts[:, j] += 3 * (ga > gh) + (gh == ga)
            gd[:, i] += gh - ga; gd[:, j] += ga - gh; gf[:, i] += gh; gf[:, j] += ga
    key = pts * 1e6 + (gd + 500) * 1e3 + gf + rng.random((n, T)) * 0.1  # points, then goal difference, then goals
    pos = np.empty_like(key, dtype=int)
    pos[np.arange(n)[:, None], np.argsort(-key, 1)] = np.arange(T)
    out = tab[["club_id", "club", "played", "points", "gd"]].copy()
    out["exp_points"] = pts.mean(0).round(1)
    out["title"] = (pos == 0).mean(0)
    out["europe"] = (pos < info["europe"]).mean(0)
    out["relegated"] = (pos >= T - info["relegated"]).mean(0)
    out["exp_position"] = (pos + 1).mean(0).round(1)
    out["remaining"] = len(rem)
    return out.sort_values(["title", "exp_points"], ascending=False)


# ------------------------------------------------------------------ the run
def run_league(feats, games, comp, names, now: pd.Timestamp, days=45, sims=5000, synthetic=False) -> dict:
    info, d = LEAGUES[comp], league_dir(comp)
    cfg = load_config(comp)
    if cfg is None or set(cfg.get("features", [])) != set(LEAGUE_FEATURES):  # new inputs: pick the model again
        cfg = tune(feats, comp)
    season = season_now(feats, comp)
    lp = d / "ledger.csv"
    ledger = pd.read_csv(lp, parse_dates=["date"]) if lp.exists() else pd.DataFrame(columns=LEDGER_COLS)
    ledger = backfill(feats, comp, cfg, names, ledger, season)
    ledger, n_scored = score(ledger, feats)

    model, elo, gm, n_train = _train(feats, comp, cfg, now.normalize() + pd.Timedelta(days=1), season - cfg["lookback"])
    up = feats[(feats.competition_id == comp) & feats.result.isna() & feats.status.isin(["pre", "in"])
               & (feats.date >= now.normalize() - pd.Timedelta(days=1)) & (feats.date <= now.normalize() + pd.Timedelta(days=days))]
    if synthetic and not len(up):
        up = feats[(feats.competition_id == comp) & feats.result.isna()]
    preds = pd.DataFrame()
    if len(up):
        preds = _predict(up, model, elo, gm, cfg.get("calibration"), names, cfg, now.isoformat())
        kick = games.set_index("game_id").kickoff.reindex(up.game_id).values
        preds.insert(2, "kickoff", kick)
        preds["live"] = up.status.eq("in").values
        from ucl.learn import likely_score
        preds["likely_score"] = [likely_score(a, b) for a, b in zip(preds.xg_home, preds.xg_away)]
        preds.drop(columns=["status"]).to_csv(d / "predictions.csv", index=False)
        frozen = set(ledger.loc[ledger.status != "open", "game_id"]) | set(preds.loc[preds.live, "game_id"])
        upd = preds[~preds.game_id.isin(frozen)].drop(columns=["live", "likely_score"])
        first = ledger.set_index("game_id").first_predicted_at.to_dict() if len(ledger) else {}
        upd = upd.assign(first_predicted_at=[first.get(g, now.isoformat()) for g in upd.game_id])
        ledger = pd.concat([ledger[~ledger.game_id.isin(upd.game_id)], upd], ignore_index=True)
    elif (d / "predictions.csv").exists():
        (d / "predictions.csv").unlink()
    ledger.reindex(columns=LEDGER_COLS).sort_values(["date", "game_id"]).to_csv(lp, index=False)

    tab = table(feats, comp, season, names)
    tab.to_csv(d / "table.csv", index=False)
    sim = simulate(feats, comp, season, gm, names, tab, n=sims)
    sim.to_csv(d / "table_simulation.csv", index=False)
    run = dict(model=cfg["model"], trained_on=n_train, season=season, predicted=len(preds), scored_now=n_scored,
               remaining=int(sim.remaining.iloc[0]) if len(sim) else 0, sims=sims, updated=now.isoformat())
    (d / "run.json").write_text(json.dumps(run, indent=1))
    print(f"  {info['name']}: {cfg['model']} on {n_train} games; {len(preds)} upcoming predicted, "
          f"{n_scored} newly scored; {run['remaining']} fixtures left to simulate")
    return run


def run_all(feats, games, names, now, sims=5000, synthetic=False):
    for comp in LEAGUES:
        if (feats.competition_id == comp).any():
            try:
                run_league(feats, games, comp, names, now, sims=sims, synthetic=synthetic)
            except Exception as exc:  # one league failing must never stop the others or the Champions League run
                print(f"  ({LEAGUES[comp]['name']} skipped: {exc!r})")


def league_features(games, elo, synthetic):
    """Feature rows for European games plus the covered leagues (one pass over all history)."""
    from ucl.config import EUROPEAN
    return F.build(games, elo, synthetic, feature_comps=set(EUROPEAN) | set(LEAGUES) | set(TOP5_LEAGUES))


def hide_recent_results(games: pd.DataFrame, days: int = 21) -> pd.DataFrame:
    """Synthetic data has no future fixtures: treat its last few league weeks as not yet played."""
    g = games.copy()
    m = g.competition_id.isin(LEAGUES) & (g.date > g[g.competition_id.isin(LEAGUES)].date.max() - pd.Timedelta(days=days))
    g.loc[m, ["home_club_goals", "away_club_goals"]] = np.nan
    g.loc[m, "status"] = "pre"
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tune", action="store_true", help="re-run the backtests that pick each league's model")
    ap.add_argument("--sims", type=int, default=5000)
    args = ap.parse_args(argv)
    from ucl.games import club_names, load_all_games
    from ucl.learn import load_config as ucl_config

    synthetic = True if args.synthetic else None
    games, tmap = load_all_games(synthetic, refresh=False)
    if synthetic:
        games = hide_recent_results(games)
    names = club_names(synthetic, tmap)
    feats, _ = league_features(games, ucl_config()["elo"], synthetic)
    if args.tune:
        for comp in LEAGUES:
            tune(feats, comp, models=["elo_only", "logistic", "poisson_goals"] if synthetic else None)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    run_all(feats, games, names, now, sims=args.sims, synthetic=bool(synthetic))


if __name__ == "__main__":
    main()
