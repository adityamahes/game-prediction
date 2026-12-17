"""Leak-free match features.

Every feature for a match is computed only from games played *before* it, so
the model sees exactly what you would know on the morning of the match.

Features (the "possible factors" from the video):
  past matches / form   rolling points, goals for and against over the last 5 and 10 games
  goal stats            season-to-date points and goal difference per game
  defense               rolling goals conceded
  home field            home team's home form vs away team's away form
  matchups              head-to-head record over the last 5 meetings
  strengths/weaknesses  Elo rating (updated after every game) and squad market value
  fatigue               days since each team's previous game in any competition
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.data import load, require_columns

RESULT_LABELS = ["H", "D", "A"]  # home win, draw, away win

SIDE_FEATURES = ["elo", "form5_pts", "form5_gf", "form5_ga", "form10_pts", "season_ppg",
                 "season_gdpg", "venue_form5_pts", "rest_days", "squad_value"]
FEATURES = (
    [f"home_{f}" for f in SIDE_FEATURES] + [f"away_{f}" for f in SIDE_FEATURES]
    + ["elo_diff", "form5_pts_diff", "season_ppg_diff", "squad_value_diff", "h2h_home_pts"]
)


def _elo_h2h(g: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0) -> pd.DataFrame:
    """Pre-match Elo for both sides and head-to-head points of the home side."""
    ratings: dict[int, float] = {}
    meetings: dict[frozenset, list[tuple[int, float, float]]] = {}
    first_season = g["season"].min()
    season = None
    out = np.full((len(g), 3), np.nan)
    for i, r in enumerate(g.itertuples(index=False)):
        if r.season != season:  # regress ratings a little towards the mean each summer
            season = r.season
            ratings = {t: 0.8 * v + 0.2 * 1500 for t, v in ratings.items()}
        h, a = r.home_club_id, r.away_club_id
        start = 1500.0 if r.season == first_season else 1440.0  # newcomers are usually promoted sides
        rh, ra = ratings.setdefault(h, start), ratings.setdefault(a, start)
        past = meetings.get(frozenset((h, a)), [])[-5:]
        if past:
            pts = [3 * (gf > ga) + (gf == ga) if t == h else 3 * (ga > gf) + (gf == ga) for t, gf, ga in past]
            out[i, 2] = np.mean(pts)
        out[i, 0], out[i, 1] = rh, ra
        if np.isnan(r.home_club_goals) or np.isnan(r.away_club_goals):
            continue  # fixture not played yet
        gh, ga = r.home_club_goals, r.away_club_goals
        expected = 1 / (1 + 10 ** ((ra - rh - home_adv) / 400))
        actual = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        gd = abs(gh - ga)
        mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        delta = k * mult * (actual - expected)
        ratings[h], ratings[a] = rh + delta, ra - delta
        meetings.setdefault(frozenset((h, a)), []).append((h, gh, ga))
    return pd.DataFrame(out, columns=["home_elo", "away_elo", "h2h_home_pts"], index=g.index)


def _squad_values(g: pd.DataFrame, synthetic: bool | None) -> pd.DataFrame:
    """Total market value of the players each club fielded in each game (value as of that day)."""
    try:
        apps = load("appearances", synthetic)
        vals = load("player_valuations", synthetic)
    except Exception as exc:  # the feature is optional
        print(f"  (squad value feature skipped: {exc})")
        return pd.DataFrame(columns=["game_id", "club_id", "lineup_value"])
    apps = apps[apps["game_id"].isin(g["game_id"])][["game_id", "player_id", "player_club_id", "date"]]
    apps = apps.dropna(subset=["date"]).sort_values("date")
    vals = vals[["player_id", "date", "market_value_in_eur"]].dropna().sort_values("date")
    merged = pd.merge_asof(apps, vals, on="date", by="player_id", direction="backward")
    out = (merged.groupby(["game_id", "player_club_id"])["market_value_in_eur"].sum(min_count=1)
           .reset_index().rename(columns={"player_club_id": "club_id", "market_value_in_eur": "lineup_value"}))
    return out


def build_features(games: pd.DataFrame | None = None, league: str = "GB1",
                   synthetic: bool | None = None, extra_fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per league match with FEATURES and the result (NaN for unplayed fixtures)."""
    all_games = load("games", synthetic) if games is None else games.copy()
    require_columns(all_games, ["game_id", "competition_id", "season", "date", "home_club_id", "away_club_id",
                                "home_club_goals", "away_club_goals"], "games")
    if extra_fixtures is not None and len(extra_fixtures):
        all_games = pd.concat([all_games, extra_fixtures], ignore_index=True)
    all_games["date"] = pd.to_datetime(all_games["date"])
    g = all_games[all_games["competition_id"] == league].sort_values(["date", "game_id"]).reset_index(drop=True)
    if g.empty:
        raise ValueError(f"No games found for competition '{league}'.")

    g = g.join(_elo_h2h(g))

    # ---- long format: one row per (team, game)
    home = pd.DataFrame(dict(game_id=g.game_id, date=g.date, season=g.season, team=g.home_club_id,
                             gf=g.home_club_goals, ga=g.away_club_goals, is_home=1))
    away = pd.DataFrame(dict(game_id=g.game_id, date=g.date, season=g.season, team=g.away_club_id,
                             gf=g.away_club_goals, ga=g.home_club_goals, is_home=0))
    long = pd.concat([home, away]).sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    long["pts"] = np.where(long.gf.isna(), np.nan, 3 * (long.gf > long.ga) + (long.gf == long.ga))
    long["gd"] = long.gf - long.ga

    def prior(series_group, window, func="mean"):
        return series_group.transform(lambda s: getattr(s.shift(1).rolling(window, min_periods=1), func)())

    by_team = long.groupby("team")
    long["form5_pts"] = prior(by_team["pts"], 5)
    long["form5_gf"] = prior(by_team["gf"], 5)
    long["form5_ga"] = prior(by_team["ga"], 5)
    long["form10_pts"] = prior(by_team["pts"], 10)
    by_season = long.groupby(["team", "season"])
    long["season_ppg"] = by_season["pts"].transform(lambda s: s.shift(1).expanding().mean())
    long["season_gdpg"] = by_season["gd"].transform(lambda s: s.shift(1).expanding().mean())
    long["venue_form5_pts"] = prior(long.groupby(["team", "is_home"])["pts"], 5)

    # squad strength: average log value of the lineups in the team's previous 5 league games
    sv = _squad_values(g, synthetic)
    long = long.merge(sv, left_on=["game_id", "team"], right_on=["game_id", "club_id"], how="left")
    long = long.sort_values(["team", "date", "game_id"]).reset_index(drop=True)
    long["log_lineup_value"] = np.log1p(long["lineup_value"])
    long["squad_value"] = prior(long.groupby("team")["log_lineup_value"], 5)

    # rest days, using every competition (cups and Europe add fatigue)
    sched = pd.concat([all_games[["game_id", "date", "home_club_id"]].rename(columns={"home_club_id": "team"}),
                       all_games[["game_id", "date", "away_club_id"]].rename(columns={"away_club_id": "team"})])
    sched = sched.drop_duplicates().sort_values(["team", "date", "game_id"])
    sched["rest_days"] = sched.groupby("team")["date"].diff().dt.days.clip(upper=21)
    long = long.merge(sched[["game_id", "team", "rest_days"]], on=["game_id", "team"], how="left")

    cols = ["elo"] + [c for c in SIDE_FEATURES if c != "elo"]
    side = long.set_index(["game_id", "is_home"])[[c for c in cols if c != "elo"]]
    for flag, prefix in ((1, "home_"), (0, "away_")):
        part = side.xs(flag, level="is_home").add_prefix(prefix)
        g = g.merge(part, left_on="game_id", right_index=True, how="left")

    g["elo_diff"] = g.home_elo - g.away_elo
    g["form5_pts_diff"] = g.home_form5_pts - g.away_form5_pts
    g["season_ppg_diff"] = g.home_season_ppg - g.away_season_ppg
    g["squad_value_diff"] = g.home_squad_value - g.away_squad_value

    played = g.home_club_goals.notna() & g.away_club_goals.notna()
    g["result"] = np.select([g.home_club_goals > g.away_club_goals, g.home_club_goals == g.away_club_goals],
                            [0, 1], default=2).astype(float)
    g.loc[~played, "result"] = np.nan
    return g
