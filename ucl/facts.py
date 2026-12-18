"""Team sheets for the games on the dashboard, computed from the game history the
models already use (Transfermarkt + the live feed): form, home/away record, goal
trends, domestic league position, Elo rank, rest, the next fixture and the
head-to-head. Written to state/facts.json.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ucl.config import STATE_DIR

FACTS = STATE_DIR / "facts.json"
COMP_NAMES = {
    "CL": "Champions League", "EL": "Europa League", "UCOL": "Conference League", "USC": "Super Cup",
    "CLQ": "UCL qualifier", "ELQ": "UEL qualifier", "ECLQ": "UECL qualifier",
    "GB1": "Premier League", "ES1": "La Liga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1",
    "PO1": "Liga Portugal", "NL1": "Eredivisie", "BE1": "Pro League", "TR1": "Süper Lig", "SC1": "Scottish Prem",
    "RU1": "Russian PL", "UKR1": "Ukrainian PL", "GR1": "Super League", "DK1": "Superliga", "A1": "Austrian BL",
    "C1": "Swiss SL", "TS1": "Czech Liga", "NO1": "Eliteserien", "SE1": "Allsvenskan", "PL1": "Ekstraklasa",
    "RO1": "Liga I", "SER1": "SuperLiga", "KR1": "HNL",
}


def season_start(d: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(d.year if d.month >= 7 else d.year - 1, 7, 1)


def _played(games: pd.DataFrame) -> pd.DataFrame:
    return games[(games.status == "post") & games.home_club_goals.notna() & games.away_club_goals.notna()]


def _record(rows: pd.DataFrame, club: int) -> dict:
    gf = np.where(rows.home_club_id == club, rows.home_club_goals, rows.away_club_goals)
    ga = np.where(rows.home_club_id == club, rows.away_club_goals, rows.home_club_goals)
    return dict(p=int(len(rows)), w=int((gf > ga).sum()), d=int((gf == ga).sum()), l=int((gf < ga).sum()),
                gf=int(gf.sum()), ga=int(ga.sum()))


def league_table_position(played: pd.DataFrame, comp: str, season_from: pd.Timestamp, club: int) -> dict | None:
    lg = played[(played.competition_id == comp) & (played.date >= season_from)]
    if len(lg) < 20:
        return None
    clubs = set(lg.home_club_id) | set(lg.away_club_id)
    if club not in clubs:
        return None
    rows = []
    for c in clubs:
        m = lg[(lg.home_club_id == c) | (lg.away_club_id == c)]
        r = _record(m, c)
        rows.append((c, 3 * r["w"] + r["d"], r["gf"] - r["ga"], r["gf"], r["p"]))
    rows.sort(key=lambda x: (-x[1], -x[2], -x[3]))
    for i, (c, pts, gd, gf, p) in enumerate(rows, 1):
        if c == club:
            return dict(pos=i, of=len(rows), pts=int(pts), p=int(p), comp=comp, name=COMP_NAMES.get(comp, comp))
    return None


def club_facts(games: pd.DataFrame, played: pd.DataFrame, club: int, when: pd.Timestamp, names: dict,
               league: str | None) -> dict:
    mine = played[((played.home_club_id == club) | (played.away_club_id == club)) & (played.date < when.normalize())]
    mine = mine.sort_values("date")
    out: dict = {}
    if len(mine):
        last = mine.tail(5)
        out["form"] = []
        for r in last.itertuples():
            home = r.home_club_id == club
            gf, ga = (r.home_club_goals, r.away_club_goals) if home else (r.away_club_goals, r.home_club_goals)
            out["form"].append(dict(r="W" if gf > ga else "D" if gf == ga else "L", s=f"{int(gf)}-{int(ga)}",
                                    opp=names.get(r.away_club_id if home else r.home_club_id, "?"),
                                    ha="H" if home else "A", comp=COMP_NAMES.get(r.competition_id, r.competition_id),
                                    d=str(pd.Timestamp(r.date).date())))
        before = games[((games.home_club_id == club) | (games.away_club_id == club)) & (games.date < when.normalize())]
        out["last_date"] = str(pd.Timestamp(before.date.max()).date())  # played or still to be played
        s0 = season_start(when)
        season = mine[mine.date >= s0]
        out["home"] = _record(season[season.home_club_id == club], club)
        out["away"] = _record(season[season.away_club_id == club], club)
        out["season"] = _record(season, club)
        t10 = mine.tail(10)
        gf = np.where(t10.home_club_id == club, t10.home_club_goals, t10.away_club_goals)
        ga = np.where(t10.home_club_id == club, t10.away_club_goals, t10.home_club_goals)
        out["l10"] = dict(n=int(len(t10)), gf=round(float(gf.mean()), 1), ga=round(float(ga.mean()), 1),
                          cs=int((ga == 0).sum()), btts=int(((gf > 0) & (ga > 0)).sum()), o25=int((gf + ga > 2.5).sum()))
        if league:
            pos = league_table_position(played, league, s0, club)
            if pos:
                out["league"] = pos
    nxt = games[((games.home_club_id == club) | (games.away_club_id == club)) & (games.status != "post")
                & (games.date > when.normalize())].sort_values("date")
    if len(nxt):
        r = nxt.iloc[0]
        home = r.home_club_id == club
        out["next"] = dict(opp=names.get(r.away_club_id if home else r.home_club_id, "?"), ha="H" if home else "A",
                           d=str(pd.Timestamp(r.date).date()), comp=COMP_NAMES.get(r.competition_id, r.competition_id))
    return out


def head_to_head(played: pd.DataFrame, a: int, b: int, names: dict, n: int = 5) -> dict:
    m = played[((played.home_club_id == a) & (played.away_club_id == b)) | ((played.home_club_id == b) & (played.away_club_id == a))]
    m = m.sort_values("date")
    rec = _record(m, a) if len(m) else None
    return dict(n=int(len(m)), rec=rec, since=str(pd.Timestamp(played.date.min()).year),
                last=[dict(d=str(pd.Timestamp(r.date).date()), home=names.get(r.home_club_id, "?"),
                           away=names.get(r.away_club_id, "?"), s=f"{int(r.home_club_goals)}-{int(r.away_club_goals)}",
                           comp=COMP_NAMES.get(r.competition_id, r.competition_id)) for r in m.tail(n).iloc[::-1].itertuples()])


def build(games: pd.DataFrame, ratings: pd.DataFrame, names: dict, shown: pd.DataFrame, now: pd.Timestamp) -> dict:
    """``shown``: prediction rows (game_id, date, home_club_id, away_club_id) for the games on the dashboard."""
    played = _played(games)
    r = ratings.copy()
    r["last_game"] = pd.to_datetime(r.last_game)
    active = r[r.last_game >= now - pd.Timedelta(days=365)].sort_values("elo", ascending=False).reset_index(drop=True)
    rank = {c: i + 1 for i, c in enumerate(active.club_id)}
    elo = dict(zip(r.club_id, r.elo))
    league = dict(zip(r.club_id, r.league))
    clubs, gms = {}, {}
    for g in shown.itertuples():
        when = pd.Timestamp(g.date)
        for c in (int(g.home_club_id), int(g.away_club_id)):
            key = f"{c}@{when.date()}"
            if key in clubs:
                continue
            lg = league.get(c)
            f = club_facts(games, played, c, when, names, lg if isinstance(lg, str) else None)
            f["elo"] = round(float(elo[c])) if c in elo else None
            f["elo_rank"] = rank.get(c)
            f["elo_of"] = len(active)
            clubs[key] = f
        gms[str(int(g.game_id))] = head_to_head(played, int(g.home_club_id), int(g.away_club_id), names)
    out = dict(updated=now.isoformat(), clubs=clubs, games=gms)
    FACTS.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(f"  team sheets: {len(clubs)} clubs, {len(gms)} games")
    return out
