"""Rank transfer targets for a club's weakest position groups.

Each candidate gets a score built from:
  performance  position-specific: goal involvement for attackers, minutes and
               creativity for midfielders, minutes and team defence for defenders
  upgrade      how their market value compares with the club's current starters
               (a cheap proxy for "would they actually start?")
  value        if the player value model is trained, how undervalued they look
  age          small bonus for 21-27 year olds (prime and resale value)
Candidates must fit the budget and age limit and play in one of the chosen leagues.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scout.squad import active_mask, position_group

ATTACK, MIDFIELD = {"ST", "W", "AM"}, {"CM", "DM"}


def _z(s: pd.Series) -> pd.Series:
    sd = s.std()
    return (s - s.mean()) / sd if sd and not np.isnan(sd) else s * 0


def latest_form(ps: pd.DataFrame, season: int) -> pd.DataFrame:
    """Latest season's numbers; if a player has barely played this season, fall back to last season."""
    cur = ps[ps.season == season].set_index("player_id")
    prev = ps[ps.season == season - 1].set_index("player_id")
    thin = cur.index[cur.minutes < 450].intersection(prev.index)
    cur.loc[thin, prev.columns.intersection(cur.columns)] = prev.loc[thin, prev.columns.intersection(cur.columns)]
    missing = prev.index.difference(cur.index)
    return pd.concat([cur, prev.loc[missing]]).reset_index()


def recommend(needs: pd.DataFrame, club_id: int, players: pd.DataFrame, ps: pd.DataFrame, season: int,
              budget: float, max_age: float, leagues: list[str], per_group: int = 5,
              value_model: dict | None = None) -> pd.DataFrame:
    groups = list(needs.group)
    form = latest_form(ps, season)
    pool = players[active_mask(players, season) & (players.current_club_id != club_id)
                   & players.market_value_in_eur.between(1, budget)].copy()
    if "current_club_domestic_competition_id" in pool:
        pool = pool[pool.current_club_domestic_competition_id.isin(leagues)]
    pool["group"] = [position_group(s, p) for s, p in zip(pool.get("sub_position"), pool.position)]
    pool = pool[pool.group.isin(groups)]
    keep = ["player_id", "season", "minutes", "minutes_share", "goals", "assists", "ga_p90", "assists_p90",
            "cards_p90", "club_gdpg", "club_ppg", "club_in_europe", "age", "league_id"]
    pool = pool.merge(form[[c for c in keep if c in form.columns]], on="player_id", how="inner")
    pool = pool[(pool.age <= max_age) & (pool.minutes_share >= 0.3)]
    if pool.empty:
        return pool

    if value_model is not None:
        from player_value.features import design_matrix

        rows = form.set_index("player_id").loc[pool.player_id].reset_index()
        pool["model_value"] = np.expm1(value_model["model"].predict(design_matrix(rows, value_model["columns"])))
        pool["value_gap"] = np.log(pool.model_value / pool.market_value_in_eur).clip(-1, 1)
    else:
        pool["model_value"], pool["value_gap"] = np.nan, 0.0

    starters = needs.set_index("group").starter_log_value
    parts = []
    for g, grp in pool.groupby("group"):
        grp = grp.copy()
        if g in ATTACK:
            perf = _z(grp.ga_p90) + 0.5 * _z(grp.minutes_share)
        elif g in MIDFIELD:
            perf = _z(grp.minutes_share) + 0.6 * _z(grp.assists_p90) + 0.3 * _z(grp.ga_p90) + 0.3 * _z(grp.club_gdpg)
        else:  # GK, CB, FB: trusted starters in good defences
            perf = _z(grp.minutes_share) + 0.6 * _z(grp.club_gdpg) - 0.2 * _z(grp.cards_p90)
        grp["performance"] = perf
        grp["upgrade"] = np.log1p(grp.market_value_in_eur) - starters.get(g, 0)
        grp["score"] = (grp.performance + 0.6 * grp.upgrade.clip(-2, 1.5) + 0.8 * grp.value_gap
                        + 0.3 * grp.age.between(21, 27).astype(float))
        # don't recommend clear downgrades on the current starters
        grp = grp[grp.upgrade > -0.7] if (grp.upgrade > -0.7).sum() >= 3 else grp
        parts.append(grp.sort_values("score", ascending=False).head(per_group))
    out = pd.concat(parts)
    order = {g: i for i, g in enumerate(groups)}
    return out.sort_values(["group", "score"], key=lambda s: s.map(order) if s.name == "group" else -s)
