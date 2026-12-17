"""Squad analysis: where is a club strong, and where does it need a signing?

Players are grouped into eight position groups. For each group we look at:
  quality  market value of the likely starters vs the same position at other
           clubs, and vs the rest of the squad on the same position-adjusted
           scale (a group well below the club's own standard is the weak link)
  depth    how many senior options there are vs a typical squad
  age      starters aged 31+ need a successor soon
  contract players whose contract ends within a year
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_OF = {
    "Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB",
    "Defensive Midfield": "DM", "Central Midfield": "CM", "Left Midfield": "CM", "Right Midfield": "CM",
    "Attacking Midfield": "AM", "Left Winger": "W", "Right Winger": "W", "Centre-Forward": "ST",
    "Second Striker": "ST",
}
BROAD_FALLBACK = {"Goalkeeper": "GK", "Defender": "CB", "Midfield": "CM", "Attack": "ST"}
GROUP_NAMES = {"GK": "Goalkeeper", "CB": "Centre-back", "FB": "Full-back", "DM": "Defensive midfield",
               "CM": "Central midfield", "AM": "Attacking midfield", "W": "Winger", "ST": "Striker"}
STARTERS = {"GK": 1, "CB": 2, "FB": 2, "DM": 1, "CM": 2, "AM": 1, "W": 2, "ST": 1}
IDEAL_DEPTH = {"GK": 2, "CB": 4, "FB": 4, "DM": 2, "CM": 3, "AM": 2, "W": 4, "ST": 2}


def position_group(sub_position, position) -> str:
    return GROUP_OF.get(sub_position) or BROAD_FALLBACK.get(position, "CM")


def active_mask(players: pd.DataFrame, season: int) -> pd.Series:
    """Players still active. If the newest season's `last_season` values haven't caught up yet
    (early in a season), fall back to players active last season too."""
    now, recent = players.last_season >= season, players.last_season >= season - 1
    return now if now.sum() >= 0.5 * recent.sum() else recent


def current_squads(players: pd.DataFrame, season: int) -> pd.DataFrame:
    sq = players[active_mask(players, season) & players.current_club_id.notna()].copy()
    sq["group"] = [position_group(s, p) for s, p in zip(sq.get("sub_position"), sq.position)]
    sq["log_value"] = np.log1p(sq.market_value_in_eur.fillna(0))
    return sq


def _group_table(squad: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for g in STARTERS:
        grp = squad[squad.group == g].sort_values("market_value_in_eur", ascending=False)
        starters = grp.head(STARTERS[g])
        age = (ref_date - pd.to_datetime(grp.date_of_birth)).dt.days / 365.25
        st_age = age.loc[starters.index]
        expiring = 0
        if "contract_expiration_date" in grp:
            exp = pd.to_datetime(grp.contract_expiration_date)
            expiring = int(((exp - ref_date).dt.days.between(-1, 365)).sum())
        rows.append(dict(
            group=g, players=len(grp), depth_short=max(0, IDEAL_DEPTH[g] - len(grp)),
            starter_value=float(starters.market_value_in_eur.mean()) if len(starters) else 0.0,
            starter_log_value=float(starters.log_value.mean()) if len(starters) else 0.0,
            starter_age=float(st_age.mean()) if len(st_age) else np.nan,
            aging_starters=int((st_age >= 31).sum()), expiring_contracts=expiring,
            best_player=starters.iloc[0]["name"] if len(starters) else "-",
            names=", ".join(grp.name.head(5)),
        ))
    return pd.DataFrame(rows)


def analyze_squad(club_id: int, players: pd.DataFrame, league_club_ids: list[int], season: int,
                  ref_date: pd.Timestamp) -> pd.DataFrame:
    """One row per position group with a need score (higher = bigger need)."""
    sq = current_squads(players, season)
    mine = _group_table(sq[sq.current_club_id == club_id], ref_date)
    if mine.players.sum() == 0:
        raise ValueError("No current players found for this club.")

    # league comparison: rank of this club's starters in each group (1 = best)
    league = {cid: _group_table(sq[sq.current_club_id == cid], ref_date).set_index("group").starter_log_value
              for cid in league_club_ids if cid != club_id}
    league_df = pd.DataFrame(league)
    mine["league_rank"] = [int((league_df.loc[g] > v).sum()) + 1 if g in league_df.index else np.nan
                           for g, v in zip(mine.group, mine.starter_log_value)]
    mine["league_clubs"] = len(league_df.columns) + 1

    # within-squad comparison: how far below the club's own standard is this group? Positions are
    # priced differently (keepers are cheaper than wingers), so compare each group with the league
    # median for that group first, then with the rest of the squad.
    league_median = league_df.median(axis=1)
    mine["vs_league"] = mine.starter_log_value - mine.group.map(league_median).fillna(0)
    team_level = np.average(mine.vs_league, weights=[STARTERS[g] for g in mine.group])
    mine["gap_to_squad"] = team_level - mine.vs_league
    mine["need_score"] = (
        1.0 * mine.gap_to_squad.clip(lower=0)
        + 0.6 * mine.depth_short
        + 0.35 * mine.aging_starters
        + 0.15 * mine.expiring_contracts
        + 0.4 * ((mine.league_rank - 1) / (mine.league_clubs - 1)).fillna(0.5)
    )
    mine["position"] = mine.group.map(GROUP_NAMES)
    return mine.sort_values("need_score", ascending=False).reset_index(drop=True)
