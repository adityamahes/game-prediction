"""Predict win / draw / loss probabilities for upcoming fixtures.

    python -m match_predictor.predict --home Arsenal --away Chelsea
    python -m match_predictor.predict --fixtures fixtures.csv   # columns: home,away[,date]

Run ``python -m match_predictor.train`` first. The features for each fixture are
built from every game played up to now, exactly as in training.
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd

from common.data import MODELS_DIR, load, resolve_club, short_name
from match_predictor.features import build_features


def predict_fixtures(fixtures: list[tuple[str, str, str | None]], synthetic: bool | None = None) -> pd.DataFrame:
    tag = "_synthetic" if synthetic else ""
    path = MODELS_DIR / f"match_predictor{tag}.joblib"
    if not path.exists():
        raise SystemExit(f"{path} not found. Train first: python -m match_predictor.train"
                         + (" --synthetic" if synthetic else ""))
    bundle = joblib.load(path)
    league = bundle["league"]

    games = load("games", synthetic)
    league_games = games[games.competition_id == league]
    latest = league_games.season.max()
    current_ids = set(league_games[league_games.season == latest][["home_club_id", "away_club_id"]].values.ravel())
    clubs = load("clubs", synthetic)
    clubs = clubs[clubs.club_id.isin(current_ids)]

    last_date = pd.to_datetime(games.date).max()
    rows = []
    for i, (home, away, date) in enumerate(fixtures):
        h, a = resolve_club(home, clubs), resolve_club(away, clubs)
        d = pd.Timestamp(date) if date else max(pd.Timestamp.today().normalize(), last_date + pd.Timedelta(days=1))
        rows.append(dict(game_id=-(i + 1), competition_id=league, season=latest, date=d,
                         home_club_id=h.club_id, away_club_id=a.club_id, home_club_goals=float("nan"),
                         away_club_goals=float("nan"), home_club_name=h["name"], away_club_name=a["name"]))
    fx = pd.DataFrame(rows)
    feats = build_features(games, league=league, synthetic=synthetic, extra_fixtures=fx)
    feats = feats[feats.game_id < 0].sort_values("game_id", ascending=False)
    proba = bundle["model"].predict_proba(feats[bundle["features"]])
    out = pd.DataFrame(dict(
        date=feats.date.dt.date.values,
        home=feats.home_club_name.map(short_name).values, away=feats.away_club_name.map(short_name).values,
        home_win=proba[:, 0], draw=proba[:, 1], away_win=proba[:, 2],
        home_elo=feats.home_elo.round().values, away_elo=feats.away_elo.round().values))
    out["pick"] = out[["home_win", "draw", "away_win"]].idxmax(axis=1).map(
        {"home_win": "Home win", "draw": "Draw", "away_win": "Away win"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home")
    ap.add_argument("--away")
    ap.add_argument("--date", help="match date, YYYY-MM-DD (default: today)")
    ap.add_argument("--fixtures", help="CSV with columns home,away and optionally date")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)
    if args.fixtures:
        f = pd.read_csv(args.fixtures)
        fixtures = [(r.home, r.away, getattr(r, "date", None)) for r in f.itertuples()]
    elif args.home and args.away:
        fixtures = [(args.home, args.away, args.date)]
    else:
        ap.error("give --home and --away, or --fixtures")
    out = predict_fixtures(fixtures, synthetic=True if args.synthetic else None)
    show = out.copy()
    for c in ("home_win", "draw", "away_win"):
        show[c] = (show[c] * 100).round(1).astype(str) + "%"
    print(show.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
