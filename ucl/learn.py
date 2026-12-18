"""The learning loop: run it as often as you like (the GitHub workflow runs it
every few hours, more often on Champions League nights).

    python -m ucl.learn
    python -m ucl.learn --synthetic   # offline demo

Each run:
 1. pulls new results and fixtures from the live feed;
 2. scores every earlier prediction whose game has now finished (the ledger).
    Finished games of this season with no logged prediction (before the system
    existed, or a missed run) are replayed as if live: trained only on games
    before that day, predicted, then scored. These are marked "backfilled";
 3. learns from the new results:
      - Elo ratings update after every game, so a shock result moves the
        ratings straight away (bigger surprises -> bigger updates);
      - the model is refit on all games up to now, with recent seasons
        weighted more if the backtest found that helps;
      - the calibration layer is refit on the model's own logged mistakes:
        if it keeps over-rating favourites or under-predicting draws, the
        temperature and draw adjustment shift to correct it;
 4. predicts every upcoming Champions League game, logs those predictions,
    and simulates the rest of the season (qualification and title odds);
 5. writes state/REPORT.md, state/predictions.csv, state/elo_ratings.csv.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ucl import features as F
from ucl import leagues
from ucl import models as M
from ucl.backtest import SCOPES, sample_weights
from ucl.config import ELO_TABLE, LEDGER, MODEL_CONFIG, OOF, PREDICTIONS, REPORT, STATE_DIR, UCL
from ucl.games import club_names, load_all_games
from ucl.simulate import EloGoals, simulate_season

DEFAULT_CONFIG = dict(elo=F.DEFAULT_ELO, model="ensemble", scope="euro", lookback=10, half_life=3.0,
                      features=F.FEATURES, calibration=None)
LEDGER_COLS = ["game_id", "date", "kickoff", "round", "home_club_id", "away_club_id", "home", "away",
               "p_home", "p_draw", "p_away", "raw_home", "raw_draw", "raw_away", "elo_home", "elo_draw", "elo_away",
               "xg_home", "xg_away", "model", "first_predicted_at", "predicted_at", "status",
               "home_goals", "away_goals", "result", "correct", "log_loss", "elo_log_loss"]


def load_config() -> dict:
    if MODEL_CONFIG.exists():
        return {**DEFAULT_CONFIG, **json.loads(MODEL_CONFIG.read_text())}
    print("  (no tuned config yet - using defaults; run `python -m ucl.backtest` to tune)")
    return dict(DEFAULT_CONFIG)


def load_ledger() -> pd.DataFrame:
    if LEDGER.exists():
        return pd.read_csv(LEDGER, parse_dates=["date"])
    return pd.DataFrame(columns=LEDGER_COLS)


def score_ledger(ledger: pd.DataFrame, feats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill in results for open predictions whose games have finished. Returns (ledger, newly scored)."""
    if not len(ledger):
        return ledger, ledger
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
    return ledger, ledger[open_]


def learn_calibration(ledger: pd.DataFrame, prior: dict | None, min_n: int = 30) -> dict | None:
    """Refit temperature + draw shift on the model's own mistakes: its out-of-sample backtest
    predictions plus every scored live prediction. Live ones count double and recent ones count
    more (half-life one season), so the correction follows how the model is doing now."""
    s = ledger[ledger.status == "scored"]
    parts = []
    if OOF.exists():
        o = pd.read_csv(OOF, parse_dates=["date"])
        o = o[~o.game_id.isin(s.game_id)]
        parts.append(o.assign(weight=1.0))
    if len(s):
        parts.append(s[["game_id", "date", "raw_home", "raw_draw", "raw_away", "result"]].assign(weight=2.0))
    if not parts or sum(len(x) for x in parts) < min_n:
        return prior
    d = pd.concat(parts, ignore_index=True)
    w = d.weight.values * sample_weights(pd.to_datetime(d.date), pd.Timestamp.now(), 1.0)
    cal = M.fit_calibration(d[["raw_home", "raw_draw", "raw_away"]].astype(float).values, d.result.astype(int).values, w)
    cal["source"] = f"{len(s)} live + {len(d) - len(s)} backtest predictions"
    return cal


def backfill(feats: pd.DataFrame, cfg: dict, season: int, names: dict, ledger: pd.DataFrame) -> pd.DataFrame:
    """Replay this season's finished Champions League match days as if live: for each match day,
    train only on games before it, predict it, and log the predictions (scored straight away)."""
    cl = feats[(feats.competition_id == UCL) & (feats.season == season) & feats.result.notna()]
    rows = []
    for day in sorted(cl.date.unique()):
        day = pd.Timestamp(day)
        todo = cl[(cl.date == day) & ~cl.game_id.isin(ledger.game_id)]
        if not len(todo):
            continue
        model, elo_model, goals_model, _ = train_final(feats[feats.date < day], cfg, day)
        raw = model.predict_proba(todo)
        p = M.apply_calibration(raw, cfg.get("calibration"))
        pe = elo_model.predict_proba(todo)
        lh, la = goals_model.expected_goals(todo)
        rows.append(pd.DataFrame(dict(
            game_id=todo.game_id.values, date=todo.date.values, round=todo["round"].values,
            home_club_id=todo.home_club_id.values, away_club_id=todo.away_club_id.values,
            home=todo.home_club_id.map(names).values, away=todo.away_club_id.map(names).values,
            p_home=p[:, 0], p_draw=p[:, 1], p_away=p[:, 2], raw_home=raw[:, 0], raw_draw=raw[:, 1], raw_away=raw[:, 2],
            elo_home=pe[:, 0], elo_draw=pe[:, 1], elo_away=pe[:, 2], xg_home=lh, xg_away=la,
            model=cfg["model"] + " (backfilled)", first_predicted_at=(day - pd.Timedelta(days=1)).isoformat(),
            predicted_at=(day - pd.Timedelta(days=1)).isoformat(), status="open")))
    if rows:
        ledger = pd.concat([ledger, *rows], ignore_index=True)
        print(f"  backfilled {sum(len(r) for r in rows)} predictions for this season's finished games")
    return ledger


def train_final(feats: pd.DataFrame, cfg: dict, now: pd.Timestamp):
    season_now = now.year if now.month >= 7 else now.year - 1
    feats = feats[feats.date < now.normalize() + pd.Timedelta(days=1)]
    rows = feats[feats.competition_id.isin(SCOPES[cfg["scope"]]) & feats.result.notna()
                 & (feats.season >= season_now - cfg["lookback"])]
    w = sample_weights(rows.date, now, cfg.get("half_life"))
    model = M.make(cfg["model"], cfg.get("features") or F.FEATURES, cfg.get("stack"), cfg.get("params"))
    M.fit(model, rows, rows.result.astype(int), w, goals=(rows.home_club_goals, rows.away_club_goals))
    elo_model = M.EloLogit().fit(rows, rows.result.astype(int), w)
    goals_model = M.PoissonGoals(cfg.get("features") or F.FEATURES)
    if hasattr(model, "expected_goals"):
        goals_model = model
    else:
        M.fit(goals_model, rows, rows.result.astype(int), w, goals=(rows.home_club_goals, rows.away_club_goals))
    return model, elo_model, goals_model, len(rows)


def likely_score(lh: float, la: float) -> str:
    from scipy.stats import poisson

    k = np.arange(7)
    grid = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    i, j = np.unravel_index(grid.argmax(), grid.shape)
    return f"{i}-{j}"


def pct(x) -> str:
    return f"{100 * x:.0f}%"


def main(argv=None, getter=None, now: datetime | None = None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--no-refresh", action="store_true", help="use the cached live feed")
    ap.add_argument("--days", type=int, default=60, help="predict games up to this many days ahead")
    ap.add_argument("--sims", type=int, default=5000)
    ap.add_argument("--no-backfill", action="store_true",
                    help="don't replay finished games that have no logged prediction (see backfill())")
    args = ap.parse_args(argv)
    synthetic = True if args.synthetic else None
    now_dt = now or datetime.now(timezone.utc)
    now_ts = pd.Timestamp(now_dt).tz_localize(None) if pd.Timestamp(now_dt).tzinfo else pd.Timestamp(now_dt)
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[{now_ts:%Y-%m-%d %H:%M} UTC] Champions League learning run")
    games, tmap = load_all_games(synthetic, refresh=not (args.no_refresh or synthetic), getter=getter, now=now_dt)
    names = club_names(synthetic, tmap)
    cfg = load_config()
    if synthetic:
        games = leagues.hide_recent_results(games)
    # line-ups first (XIs, injuries), so this run's predictions already use them
    from ucl import facts, lineups
    if not synthetic and not args.no_refresh:
        try:
            today = now_ts.normalize()
            ahead = [games[(games.competition_id == c) & (games.status != "post") & (games.date >= today)]
                     for c in ["CL", *leagues.LEAGUES]]
            lineups.update(lineups.shown_games(ahead), now=now_dt)
        except Exception as exc:  # a bonus: never let it break the run
            print(f"  (line-ups skipped: {exc!r})")
    feats, ratings = leagues.league_features(games, cfg["elo"], synthetic)
    rating = dict(zip(ratings.club_id, ratings.elo))

    # 2. score the ledger
    ledger = load_ledger()
    if not args.no_backfill:
        season_now = int(feats[feats.competition_id == UCL].season.max())
        ledger = backfill(feats, cfg, season_now, names, ledger)
    ledger, newly = score_ledger(ledger, feats)
    if len(newly):
        print(f"  scored {len(newly)} finished games: {int(newly.correct.sum())} right "
              f"({newly.correct.mean():.0%}), log loss {newly.log_loss.mean():.3f} vs Elo-only {newly.elo_log_loss.mean():.3f}")

    # 3. learn
    model, elo_model, goals_model, n_train = train_final(feats, cfg, now_ts)
    cal = learn_calibration(ledger, cfg.get("calibration"))
    (STATE_DIR / "run.json").write_text(json.dumps(dict(model=cfg["model"], trained_on=n_train, scope=cfg["scope"],
                                                        lookback=cfg["lookback"], updated=now_ts.isoformat(), sims=args.sims), indent=1))
    print(f"  retrained {cfg['model']} on {n_train} games (scope {cfg['scope']}, last {cfg['lookback']} seasons); "
          f"calibration: {('T=%.3f draw%+.3f' % (cal['temperature'], cal['draw_shift'])) if cal else 'none'}")

    # 4. predict upcoming Champions League games
    horizon = now_ts.normalize() + pd.Timedelta(days=args.days)
    up = feats[(feats.competition_id == UCL) & feats.result.isna() & (feats.status.isin(["pre", "in"]))
               & (feats.date >= now_ts.normalize() - pd.Timedelta(days=1)) & (feats.date <= horizon)].copy()
    if synthetic and not len(up):  # synthetic data has no real calendar: predict its unplayed games
        up = feats[(feats.competition_id == UCL) & feats.result.isna()].copy()
    preds = pd.DataFrame()
    if len(up):
        raw = model.predict_proba(up)
        p = M.apply_calibration(raw, cal)
        pe = elo_model.predict_proba(up)
        lh, la = goals_model.expected_goals(up)
        kick = games.set_index("game_id").kickoff.reindex(up.game_id).values
        preds = pd.DataFrame(dict(
            game_id=up.game_id.values, date=up.date.values, kickoff=kick, round=up["round"].values,
            home_club_id=up.home_club_id.values, away_club_id=up.away_club_id.values,
            home=up.home_club_id.map(names).values, away=up.away_club_id.map(names).values,
            p_home=p[:, 0], p_draw=p[:, 1], p_away=p[:, 2], raw_home=raw[:, 0], raw_draw=raw[:, 1], raw_away=raw[:, 2],
            elo_home=pe[:, 0], elo_draw=pe[:, 1], elo_away=pe[:, 2], xg_home=lh, xg_away=la,
            model=cfg["model"], predicted_at=now_ts.isoformat(), status="open", live=up.status.eq("in").values))
        preds["likely_score"] = [likely_score(a, b) for a, b in zip(preds.xg_home, preds.xg_away)]
        preds["pick"] = np.array(["home win", "draw", "away win"])[p.argmax(1)]
        preds.drop(columns=["status"]).to_csv(PREDICTIONS, index=False)
        # update the ledger: refresh open predictions until kickoff, then freeze them
        frozen = set(ledger.loc[ledger.status != "open", "game_id"]) | set(preds.loc[preds.live, "game_id"])
        upd = preds[~preds.game_id.isin(frozen)].drop(columns=["live", "likely_score", "pick"])
        first = ledger.set_index("game_id").first_predicted_at.to_dict() if len(ledger) else {}
        upd = upd.assign(first_predicted_at=[first.get(g, now_ts.isoformat()) for g in upd.game_id])
        ledger = pd.concat([ledger[~ledger.game_id.isin(upd.game_id)], upd], ignore_index=True)
        print(f"  predicted {len(preds)} upcoming Champions League games")
    else:
        print("  no Champions League games in the next %d days" % args.days)
    ledger = ledger.reindex(columns=LEDGER_COLS).sort_values(["date", "game_id"])
    ledger.to_csv(LEDGER, index=False)

    # Elo table for clubs in the current Champions League season
    season_now = int(feats[feats.competition_id == UCL].season.max())
    cur = feats[(feats.competition_id == UCL) & (feats.season == season_now)]
    cur_ids = set(cur.home_club_id) | set(cur.away_club_id)
    elo_tab = ratings.assign(club=ratings.club_id.map(names), in_ucl=ratings.club_id.isin(cur_ids))
    elo_tab = elo_tab.sort_values("elo", ascending=False)
    elo_tab.assign(elo=elo_tab.elo.round(1))[elo_tab.in_ucl | (elo_tab.elo > 1650)].to_csv(ELO_TABLE, index=False)

    # 5. simulate the rest of the season
    sim = None
    try:
        eg = EloGoals().fit(feats[(feats.competition_id.isin(SCOPES["euro"])) & (feats.season >= season_now - 5)])
        lam = preds[["game_id", "xg_home", "xg_away"]] if len(preds) else pd.DataFrame()
        sim = simulate_season(feats, season_now, lam, rating, eg, names, n=args.sims)
        if sim is not None:
            sim.to_csv(STATE_DIR / "season_simulation.csv", index=False)
    except Exception as exc:  # the simulation is a bonus; never let it break the run
        print(f"  (season simulation skipped: {exc})")

    write_report(now_ts, games, preds, ledger, cal, cfg, sim, elo_tab, n_train)

    # 6. the domestic leagues shown on the dashboard, on the same ratings
    leagues.run_all(feats, games, names, now_ts, sims=args.sims, synthetic=bool(synthetic))

    # 7. team sheets for the games the dashboard shows: form, records, head-to-head
    frames = [preds] + [pd.read_csv(leagues.league_dir(c) / "predictions.csv")
                        for c in leagues.LEAGUES if (leagues.league_dir(c) / "predictions.csv").exists()]
    shown = lineups.shown_games(frames)
    if len(shown):
        try:
            facts.build(games, ratings, names, shown, now_ts)
        except Exception as exc:
            print(f"  (team sheets skipped: {exc!r})")
    print(f"  wrote {REPORT.relative_to(STATE_DIR.parent) if STATE_DIR.parent in REPORT.parents else REPORT}")
    return dict(preds=preds, ledger=ledger, sim=sim, calibration=cal)


def write_report(now, games, preds, ledger, cal, cfg, sim, elo_tab, n_train):
    L = [f"# Champions League predictions", "",
         f"_Updated {now:%Y-%m-%d %H:%M} UTC. Results through {games[games.status == 'post'].date.max():%d %b %Y}. "
         f"Model: {cfg['model']} trained on {n_train} games (see [how it works](../README.md))._", ""]
    if len(preds):
        L += ["## Upcoming games", "", "| Date | Home | Away | Home win | Draw | Away win | Likely score | xG |",
              "|---|---|---|---|---|---|---|---|"]
        for r in preds.sort_values(["date", "kickoff"]).itertuples():
            fav = max(r.p_home, r.p_draw, r.p_away)
            b = lambda x: f"**{pct(x)}**" if x == fav else pct(x)
            L.append(f"| {pd.Timestamp(r.date):%a %d %b} | {r.home} | {r.away} | {b(r.p_home)} | {b(r.p_draw)} | "
                     f"{b(r.p_away)} | {r.likely_score} | {r.xg_home:.1f}-{r.xg_away:.1f} |")
        L.append("")
    if sim is not None:
        L += ["## Season outlook (simulated %s times)" % "5,000", "",
              "| Club | Pts (P) | Top 8 | Play-off | Out | Quarter-final | Final | **Win** |", "|---|---|---|---|---|---|---|---|"]
        for r in sim.head(20).itertuples():
            L.append(f"| {r.club} | {r.points} ({r.played}) | {pct(r.top8)} | {pct(r.playoff)} | {pct(r.out)} | "
                     f"{pct(r.reach_qf)} | {pct(r.reach_final)} | **{pct(r.win)}** |")
        L += ["", "_Knockout bracket is approximate (seeded path, no draw randomness)._", ""]
    s = ledger[ledger.status == "scored"]
    L += ["## How the live predictions have done", ""]
    if len(s):
        L += [f"- **{len(s)} games scored**: {s.correct.mean():.1%} correct, log loss {s.log_loss.mean():.3f} "
              f"(Elo-only baseline {s.elo_log_loss.mean():.3f}; lower is better; always guessing 1/3 each = 1.099)",
              f"- Draws: predicted {s.p_draw.mean():.0%} on average, actually {(s.result == 1).mean():.0%}"]
        fav = s[["p_home", "p_draw", "p_away"]].max(axis=1)
        for lo, hi in [(0, 0.45), (0.45, 0.6), (0.6, 1.01)]:
            m = (fav >= lo) & (fav < hi)
            if m.sum():
                L.append(f"- When the favourite was given {pct(lo)}-{pct(min(hi, 1))}: picked right "
                         f"{s[m].correct.mean():.0%} of {m.sum()} games (expected {fav[m].mean():.0%})")
        s2 = s.assign(p_actual=[row[["p_home", "p_draw", "p_away"]].values[int(row.result)] for _, row in s.iterrows()])
        upsets = s2.nsmallest(5, "p_actual")
        L += ["", "Biggest surprises (lowest probability given to what happened):", ""]
        for r in upsets.itertuples():
            L.append(f"- {pd.Timestamp(r.date):%d %b %Y} {r.home} {int(r.home_goals)}-{int(r.away_goals)} {r.away}: "
                     f"gave that result {pct(r.p_actual)}")
        recent = s.sort_values("date").tail(15)
        L += ["", "Latest results vs predictions:", "", "| Date | Game | Result | Predicted (H/D/A) | |", "|---|---|---|---|---|"]
        for r in recent.iloc[::-1].itertuples():
            L.append(f"| {pd.Timestamp(r.date):%d %b} | {r.home} v {r.away} | {int(r.home_goals)}-{int(r.away_goals)} | "
                     f"{pct(r.p_home)} / {pct(r.p_draw)} / {pct(r.p_away)} | {'✅' if r.correct else '❌'} |")
    else:
        L.append("No logged predictions have been scored yet; they will be after the next games are played.")
    L += ["", "## What it has learned", ""]
    if cal:
        L.append(f"- Calibration from {cal.get('source', 'the backtest')}: temperature {cal['temperature']:.3f} "
                 f"({'more' if cal['temperature'] > 1 else 'less'} spread-out probabilities), draw shift "
                 f"{cal['draw_shift']:+.3f}; log loss {cal['log_loss_before']} -> {cal['log_loss_after']}")
    bt = cfg.get("backtest_metrics")
    if bt:
        L.append(f"- Backtest ({', '.join(map(str, cfg.get('test_seasons', [])))}): {bt['accuracy']:.1%} correct, "
                 f"log loss {bt['log_loss']:.3f} on {bt['n']} games")
    e = cfg["elo"]
    L.append(f"- Elo: K={e['k']:g}, home advantage {e['home_adv']:g} points, European games weigh x{e['k_euro']:g}, "
             f"{e['regress']:.0%} pulled back to league average each summer")
    L += ["", "## Strongest clubs in this season's Champions League (Elo)", "", "| # | Club | Elo |", "|---|---|---|"]
    for i, r in enumerate(elo_tab[elo_tab.in_ucl].head(15).itertuples(), 1):
        L.append(f"| {i} | {r.club} | {r.elo:.0f} |")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
