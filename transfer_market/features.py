"""Player snapshots for transfer market forecasting.

A snapshot is a player as he looked on a given date (1 January and 1 July of
every year): his latest market value, how it has moved, his age and role, and
what he did on the pitch in the previous 12 months. Targets look 12 months
ahead: the market value then, and whether he changed clubs in between.
Everything in a snapshot is known on its date, so backtests are honest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.data import load

HORIZON_DAYS = 365
NUMERIC = ["log_value", "mom_6m", "mom_12m", "peak_gap", "age", "age_sq", "height_in_cm", "minutes_12m",
           "games_12m", "ga_p90_12m", "minutes_share_12m", "minutes_trend", "ucl_minutes_12m", "europe_minutes_12m",
           "club_ppg_12m", "club_ucl_games_12m", "years_at_club", "moves_3y", "value_vs_club"]
CATEGORICAL = ["position", "league"]
NOT_A_CLUB = ("retired", "without club", "career break", "unknown", "ban", "unattached")


def _asof(vals: pd.DataFrame, when: pd.Timestamp, lookback_days: int):
    v = vals[(vals.date <= when) & (vals.date > when - pd.Timedelta(days=lookback_days))]
    return v.sort_values("date").groupby("player_id").tail(1).set_index("player_id")


def _club_form(games: pd.DataFrame, start, end) -> pd.DataFrame:
    g = games[(games.date >= start) & (games.date < end) & games.home_club_goals.notna()]
    dom = g[g.competition_type.eq("domestic_league")] if "competition_type" in g else g
    long = pd.concat([pd.DataFrame(dict(club_id=dom.home_club_id, pts=3 * (dom.home_club_goals > dom.away_club_goals) + (dom.home_club_goals == dom.away_club_goals))),
                      pd.DataFrame(dict(club_id=dom.away_club_id, pts=3 * (dom.away_club_goals > dom.home_club_goals) + (dom.home_club_goals == dom.away_club_goals)))])
    out = long.groupby("club_id").agg(club_ppg_12m=("pts", "mean"), club_games_12m=("pts", "size"))
    cl = g[g.competition_id == "CL"]
    out["club_ucl_games_12m"] = pd.concat([cl.home_club_id, cl.away_club_id]).value_counts()
    return out.fillna({"club_ucl_games_12m": 0})


def snapshot(when: pd.Timestamp, synthetic=None, min_value: float = 500_000, with_targets: bool = True) -> pd.DataFrame:
    vals = load("player_valuations", synthetic)
    players = load("players", synthetic)
    apps = load("appearances", synthetic)
    games = load("games", synthetic)
    transfers = load("transfers", synthetic)

    cur = _asof(vals, when, 270)
    cur = cur[cur.market_value_in_eur >= min_value]
    if cur.empty:
        return pd.DataFrame()
    v6 = _asof(vals, when - pd.Timedelta(days=182), 270).market_value_in_eur
    v12 = _asof(vals, when - pd.Timedelta(days=365), 270).market_value_in_eur
    peak = vals[vals.date <= when].groupby("player_id").market_value_in_eur.max()
    df = pd.DataFrame(index=cur.index)
    df["value"] = cur.market_value_in_eur
    df["log_value"] = np.log(df.value)
    df["mom_6m"] = np.log(df.value / v6.reindex(df.index))
    df["mom_12m"] = np.log(df.value / v12.reindex(df.index))
    df["peak_gap"] = np.log(peak.reindex(df.index) / df.value)
    df["club_id"] = cur.current_club_id
    df["league"] = cur.get("player_club_domestic_competition_id", pd.Series("unknown", index=cur.index)).fillna("unknown")

    p = players.set_index("player_id").reindex(df.index)
    df["name"] = p["name"]
    df["position"] = p["position"].fillna("unknown")
    df["sub_position"] = p.get("sub_position")
    df["height_in_cm"] = p.get("height_in_cm")
    df["age"] = (when - pd.to_datetime(p.date_of_birth)).dt.days / 365.25
    df["age_sq"] = (df.age - 25) ** 2

    a = apps[(apps.date < when) & (apps.date >= when - pd.Timedelta(days=365)) & apps.player_id.isin(df.index)]
    recent = a.date >= when - pd.Timedelta(days=182)
    agg = a.groupby("player_id").agg(minutes_12m=("minutes_played", "sum"), games_12m=("game_id", "nunique"),
                                     goals=("goals", "sum"), assists=("assists", "sum"))
    agg["minutes_recent"] = a[recent].groupby("player_id").minutes_played.sum()
    agg["ucl_minutes_12m"] = a[a.competition_id == "CL"].groupby("player_id").minutes_played.sum()
    agg["europe_minutes_12m"] = a[a.competition_id.isin(["CL", "EL", "UCOL"])].groupby("player_id").minutes_played.sum()
    df = df.join(agg)
    for c in ["minutes_12m", "games_12m", "goals", "assists", "minutes_recent", "ucl_minutes_12m", "europe_minutes_12m"]:
        df[c] = df[c].fillna(0)
    df["ga_p90_12m"] = (df.goals + df.assists) / np.maximum(df.minutes_12m, 450) * 90
    df["minutes_trend"] = df.minutes_recent - (df.minutes_12m - df.minutes_recent)

    form = _club_form(games, when - pd.Timedelta(days=365), when)
    df = df.join(form, on="club_id")
    df["minutes_share_12m"] = (df.minutes_12m / (df.club_games_12m.fillna(34) * 90)).clip(0, 1.2)
    club_avg = df.groupby("club_id").log_value.transform("mean")
    df["value_vs_club"] = df.log_value - club_avg

    t = transfers[transfers.player_id.isin(df.index)]
    past = t[t.transfer_date <= when]
    last_in = past.sort_values("transfer_date").groupby("player_id").tail(1).set_index("player_id")
    df["years_at_club"] = ((when - last_in.transfer_date) / pd.Timedelta(days=365.25)).reindex(df.index)
    df["moves_3y"] = past[past.transfer_date > when - pd.Timedelta(days=3 * 365)].groupby("player_id").size().reindex(df.index).fillna(0)

    if with_targets:
        end = when + pd.Timedelta(days=HORIZON_DAYS)
        fut = _asof(vals, end, 150).market_value_in_eur
        df["future_value"] = fut.reindex(df.index)
        df["target_change"] = np.log(df.future_value / df.value)
        moves = t[(t.transfer_date > when) & (t.transfer_date <= end)]
        dest = moves.to_club_name.astype(str).str.lower()
        real = moves[~dest.str.contains("|".join(NOT_A_CLUB))]
        df["moved"] = df.index.isin(real.player_id).astype(int)
    df["snapshot"] = when
    return df.reset_index().rename(columns={"index": "player_id"})


def snapshot_dates(first_year: int, last: pd.Timestamp) -> list[pd.Timestamp]:
    out = []
    for y in range(first_year, last.year + 1):
        for m in (1, 7):
            d = pd.Timestamp(y, m, 1)
            if d <= last:
                out.append(d)
    return out


def design(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    X = pd.concat([df[NUMERIC].astype(float), pd.get_dummies(df[CATEGORICAL].astype(str), dtype=float)], axis=1)
    return X.reindex(columns=columns, fill_value=0.0) if columns is not None else X
