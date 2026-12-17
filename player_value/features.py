"""Player-season table: one row per player per season with performance features
and the market value at the end of that season (the training target).

Features are rates and shares rather than raw totals, so a half-finished
current season can be scored with the same model as complete past seasons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.data import TOP5_LEAGUES, load, require_columns

NUMERIC = [
    "age", "age_sq", "height_in_cm", "minutes_share", "games_share", "goals_p90", "assists_p90", "ga_p90",
    "cards_p90", "club_ppg", "club_gdpg", "club_in_europe", "europe_minutes_share",
    "prev_minutes_share", "prev_ga_p90", "seasons_in_data",
]
CATEGORICAL = ["position", "sub_position", "foot", "league_id"]


def _club_season_table(games: pd.DataFrame, leagues: list[str]) -> pd.DataFrame:
    g = games[games.competition_id.isin(leagues) & games.home_club_goals.notna()]
    home = pd.DataFrame(dict(club_id=g.home_club_id, season=g.season, gf=g.home_club_goals, ga=g.away_club_goals))
    away = pd.DataFrame(dict(club_id=g.away_club_id, season=g.season, gf=g.away_club_goals, ga=g.home_club_goals))
    long = pd.concat([home, away])
    long["pts"] = 3 * (long.gf > long.ga) + (long.gf == long.ga)
    long["gd"] = long.gf - long.ga
    return long.groupby(["club_id", "season"]).agg(club_games=("pts", "size"), club_ppg=("pts", "mean"),
                                                   club_gdpg=("gd", "mean")).reset_index()


def _europe_flags(games: pd.DataFrame, synthetic) -> pd.Series:
    if "competition_type" in games.columns:
        intl = games[games.competition_type == "international_cup"]
    else:
        comps = load("competitions", synthetic)
        ids = comps.loc[comps.get("type", pd.Series(dtype=str)) == "international_cup", "competition_id"]
        intl = games[games.competition_id.isin(ids)]
    return intl.game_id


def build_player_seasons(leagues: list[str] | None = None, synthetic: bool | None = None) -> pd.DataFrame:
    leagues = leagues or TOP5_LEAGUES
    games = load("games", synthetic)
    apps = load("appearances", synthetic)
    players = load("players", synthetic)
    vals = load("player_valuations", synthetic)
    require_columns(apps, ["game_id", "player_id", "player_club_id", "competition_id", "goals", "assists",
                           "minutes_played", "yellow_cards", "red_cards"], "appearances")
    require_columns(players, ["player_id", "name", "date_of_birth", "position"], "players")

    apps = apps.merge(games[["game_id", "season", "date"]].rename(columns={"date": "game_date"}),
                      on="game_id", how="inner")
    europe_ids = set(_europe_flags(games, synthetic))
    apps["europe_minutes"] = np.where(apps.game_id.isin(europe_ids), apps.minutes_played, 0)

    league_apps = apps[apps.competition_id.isin(leagues)]
    # the club a player played most league minutes for that season
    main_club = (league_apps.groupby(["player_id", "season", "player_club_id", "competition_id"])
                 .minutes_played.sum().reset_index()
                 .sort_values("minutes_played").drop_duplicates(["player_id", "season"], keep="last")
                 .rename(columns={"player_club_id": "club_id", "competition_id": "league_id"})
                 [["player_id", "season", "club_id", "league_id"]])
    ps = league_apps.groupby(["player_id", "season"]).agg(
        games=("game_id", "nunique"), minutes=("minutes_played", "sum"), goals=("goals", "sum"),
        assists=("assists", "sum"), yellows=("yellow_cards", "sum"), reds=("red_cards", "sum"),
    ).reset_index().merge(main_club, on=["player_id", "season"])
    euro = apps.groupby(["player_id", "season"]).agg(all_minutes=("minutes_played", "sum"),
                                                     europe_minutes=("europe_minutes", "sum")).reset_index()
    ps = ps.merge(euro, on=["player_id", "season"], how="left")

    clubs = _club_season_table(games, leagues)
    ps = ps.merge(clubs, on=["club_id", "season"], how="left")
    club_europe = apps[apps.europe_minutes > 0].groupby(["player_club_id", "season"]).size().rename("n")
    ps["club_in_europe"] = [int((c, s) in club_europe.index) for c, s in zip(ps.club_id, ps.season)]

    denom = np.maximum(ps.minutes, 450) / 90  # avoid huge per-90 numbers from cameo appearances
    ps["minutes_share"] = (ps.minutes / (ps.club_games * 90)).clip(0, 1)
    ps["games_share"] = (ps.games / ps.club_games).clip(0, 1)
    ps["goals_p90"] = ps.goals / denom
    ps["assists_p90"] = ps.assists / denom
    ps["ga_p90"] = (ps.goals + ps.assists) / denom
    ps["cards_p90"] = (ps.yellows + 3 * ps.reds) / denom
    ps["europe_minutes_share"] = ps.europe_minutes / np.maximum(ps.all_minutes, 1)

    ps = ps.sort_values(["player_id", "season"])
    prev = ps.groupby("player_id")[["season", "minutes_share", "ga_p90"]].shift(1)
    consecutive = prev.season == ps.season - 1
    ps["prev_minutes_share"] = np.where(consecutive, prev.minutes_share, np.where(prev.season.isna(), np.nan, 0))
    ps["prev_ga_p90"] = np.where(consecutive, prev.ga_p90, np.nan)
    ps["seasons_in_data"] = ps.groupby("player_id").cumcount() + 1

    keep = [c for c in ["player_id", "name", "date_of_birth", "position", "sub_position", "foot", "height_in_cm",
                        "current_club_id", "current_club_name", "market_value_in_eur", "last_season"]
            if c in players.columns]
    ps = ps.merge(players[keep], on="player_id", how="left")
    ref_date = pd.to_datetime((ps.season + 1).astype(str) + "-06-30")
    ps["age"] = (ref_date - pd.to_datetime(ps.date_of_birth)).dt.days / 365.25
    ps["age_sq"] = (ps.age - 26) ** 2
    for c in CATEGORICAL:
        if c not in ps.columns:
            ps[c] = "unknown"
        ps[c] = ps[c].fillna("unknown").astype(str)
    if "height_in_cm" not in ps.columns:
        ps["height_in_cm"] = np.nan

    # target: last valuation between 1 January and 31 August after the season
    vals = vals[["player_id", "date", "market_value_in_eur"]].dropna()
    vals = vals.assign(date=pd.to_datetime(vals.date))
    vals["season"] = np.where(vals.date.dt.month <= 8, vals.date.dt.year - 1, np.nan)
    end_vals = (vals.dropna(subset=["season"]).sort_values("date")
                .groupby(["player_id", "season"]).market_value_in_eur.last().rename("value_end_of_season")
                .reset_index())
    end_vals["season"] = end_vals.season.astype(int)
    ps = ps.merge(end_vals, on=["player_id", "season"], how="left")
    return ps.rename(columns={"market_value_in_eur": "current_value"}).reset_index(drop=True)


def design_matrix(ps: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Numeric features plus one-hot categoricals, aligned to ``columns`` when given."""
    X = pd.concat([ps[NUMERIC].astype(float), pd.get_dummies(ps[CATEGORICAL], dtype=float)], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X
