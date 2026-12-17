"""One game history for everything: Transfermarkt (2012 to mid-2026) plus the
live ESPN feed (after that, including today's results and upcoming fixtures)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.data import load, short_name
from ucl import live, teams
from ucl.config import NEW_CLUB_OFFSET

GAME_COLUMNS = ["game_id", "competition_id", "season", "round", "date", "home_club_id", "away_club_id",
                "home_club_goals", "away_club_goals", "status", "neutral", "source", "kickoff"]


def season_of(dates: pd.Series) -> pd.Series:
    return np.where(dates.dt.month >= 7, dates.dt.year, dates.dt.year - 1)


def tm_games(synthetic: bool | None = None) -> pd.DataFrame:
    g = load("games", synthetic)
    g = g.dropna(subset=["home_club_id", "away_club_id", "date"]).copy()
    g["status"] = np.where(g.home_club_goals.notna() & g.away_club_goals.notna(), "post", "pre")
    g["neutral"] = g["round"].astype(str).str.lower().eq("final") & g.competition_id.isin(["CL", "EL", "UCOL", "USC"])
    g["source"] = "transfermarkt"
    g["kickoff"] = pd.NaT
    for c in ("home_club_id", "away_club_id"):
        g[c] = g[c].astype("int64")
    return g[GAME_COLUMNS]


def live_games(events: pd.DataFrame, team_map: pd.DataFrame) -> pd.DataFrame:
    if events is None or not len(events):
        return pd.DataFrame(columns=GAME_COLUMNS)
    m = team_map.set_index("espn_id").club_id
    ev = events[events.state.isin(["post", "pre", "in"])].copy()
    kickoff = pd.to_datetime(ev.date, utc=True).dt.tz_localize(None)
    out = pd.DataFrame(dict(
        game_id=-ev.event_id.astype("int64"), competition_id=ev.competition_id, season=season_of(kickoff),
        round=ev.stage.map(live.stage_to_round), date=kickoff.dt.normalize(),
        home_club_id=ev.home_espn_id.map(m).fillna(ev.home_espn_id + NEW_CLUB_OFFSET).astype("int64"),
        away_club_id=ev.away_espn_id.map(m).fillna(ev.away_espn_id + NEW_CLUB_OFFSET).astype("int64"),
        home_club_goals=np.where(ev.state == "post", ev.home_goals, np.nan),
        away_club_goals=np.where(ev.state == "post", ev.away_goals, np.nan),
        status=ev.state, neutral=ev.neutral.astype(bool), source="espn", kickoff=kickoff))
    return out


def combine(tm: pd.DataFrame, lv: pd.DataFrame) -> pd.DataFrame:
    """Transfermarkt wins where both sources have the same game (same teams within 3 days)."""
    if not len(lv):
        return tm.sort_values(["date", "game_id"]).reset_index(drop=True)
    pairs = tm[["home_club_id", "away_club_id", "date"]]
    j = lv.reset_index().merge(pairs, on=["home_club_id", "away_club_id"], how="inner", suffixes=("", "_tm"))
    dup = j.loc[(j.date - j.date_tm).abs() <= pd.Timedelta(days=3), "index"].unique()
    lv = lv.drop(index=dup)
    out = pd.concat([tm, lv], ignore_index=True)
    return out.sort_values(["date", "game_id"]).reset_index(drop=True)


def club_names(synthetic: bool | None = None, team_map: pd.DataFrame | None = None) -> dict[int, str]:
    clubs = load("clubs", synthetic)
    names = dict(zip(clubs.club_id.astype("int64"), clubs.name.map(short_name)))
    raw = load("games", synthetic)
    for idc, nc in (("home_club_id", "home_club_name"), ("away_club_id", "away_club_name")):
        for cid, nm in zip(raw[idc], raw[nc]):
            if cid == cid and nm == nm and int(cid) not in names:
                names[int(cid)] = short_name(nm)
    if team_map is not None and len(team_map):  # ESPN's names are the familiar short ones ("AEK Athens")
        for r in team_map.itertuples():
            if isinstance(r.espn_name, str) and r.espn_name:
                names[int(r.club_id)] = r.espn_name
    return names


def load_all_games(synthetic: bool | None = None, refresh: bool = False, getter=None, now=None,
                   verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(games, team_map). ``refresh=True`` pulls new results/fixtures from ESPN first."""
    tm = tm_games(synthetic)
    if refresh:
        kw = {"getter": getter} if getter else {}
        events = live.refresh(now=now, verbose=verbose, **kw)
    else:
        events = live.load_cached()
    if not len(events):
        return tm.sort_values(["date", "game_id"]).reset_index(drop=True), pd.DataFrame(
            columns=["espn_id", "espn_name", "club_id", "method", "confidence"])
    clubs = load("clubs", synthetic)[["club_id", "name", "domestic_competition_id"]]
    raw = load("games", synthetic)  # clubs outside the covered leagues only appear here (e.g. European opponents)
    extra = pd.concat([raw[["home_club_id", "home_club_name"]].set_axis(["club_id", "name"], axis=1),
                       raw[["away_club_id", "away_club_name"]].set_axis(["club_id", "name"], axis=1)]).dropna()
    extra = extra[~extra.club_id.isin(clubs.club_id)].drop_duplicates("club_id")
    clubs = pd.concat([clubs, extra.assign(domestic_competition_id=None)], ignore_index=True)
    tmap = teams.build_team_map(events, tm, clubs, teams.load_saved(), verbose=verbose)
    teams.save(tmap)
    games = combine(tm, live_games(events, tmap))
    if verbose:
        lv = games[games.source == "espn"]
        print(f"  games: {len(games) - len(lv)} from Transfermarkt (to {tm.date.max().date()}) + {len(lv)} from the "
              f"live feed ({(lv.status == 'post').sum()} finished, {(lv.status != 'post').sum()} upcoming/live)")
    return games, tmap
