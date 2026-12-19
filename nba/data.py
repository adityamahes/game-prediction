"""NBA games from ESPN's public scoreboard (no key), one request per month, cached in state/nba/.

Seasons are named by the year they end (ESPN's convention): 2027 = 2026-27. Kept: regular season,
play-in and playoffs; pre-season and the All-Star game are dropped.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pandas as pd

from ucl.config import STATE_DIR
from ucl.live import http_get

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
DIR = STATE_DIR / "nba"
GAMES = DIR / "games.csv"
FIRST_SEASON = 2016
KEEP_TYPES = {2, 3, 5}  # regular season, playoffs, play-in
GAME_URL = "https://www.espn.com/nba/game/_/gameId/{}"
EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NY", "ORL", "PHI", "TOR", "WSH"}
WEST = {"DAL", "DEN", "GS", "HOU", "LAC", "LAL", "MEM", "MIN", "NO", "OKC", "PHX", "POR", "SAC", "SA", "UTAH"}
COLS = ["event_id", "date", "season", "season_type", "state", "neutral", "home_id", "home", "home_short", "home_abbr",
        "away_id", "away", "away_short", "away_abbr", "home_score", "away_score", "venue", "city", "note", "month"]


def conference(abbr: str) -> str | None:
    return "East" if abbr in EAST else "West" if abbr in WEST else None


def parse_event(e: dict) -> dict | None:
    try:
        comp = e["competitions"][0]
        st = comp["status"]["type"]
        season = e.get("season") or {}
        if int(season.get("type", 0)) not in KEEP_TYPES:
            return None
        h = next(c for c in comp["competitors"] if c.get("homeAway") == "home")
        a = next(c for c in comp["competitors"] if c.get("homeAway") == "away")
        post = st.get("state") == "post" and st.get("completed")
        venue = comp.get("venue") or {}
        notes = comp.get("notes") or []
        return dict(
            event_id=int(e["id"]), date=e["date"], season=int(season.get("year")), season_type=int(season.get("type")),
            state="post" if post else st.get("state", "pre"), neutral=bool(comp.get("neutralSite")),
            home_id=int(h["team"]["id"]), home=h["team"].get("displayName"), home_short=h["team"].get("shortDisplayName"),
            home_abbr=h["team"].get("abbreviation"),
            away_id=int(a["team"]["id"]), away=a["team"].get("displayName"), away_short=a["team"].get("shortDisplayName"),
            away_abbr=a["team"].get("abbreviation"),
            home_score=float(h["score"]) if post else None, away_score=float(a["score"]) if post else None,
            venue=venue.get("fullName"), city=(venue.get("address") or {}).get("city"),
            note=(notes[0].get("headline") if notes else None))
    except (KeyError, StopIteration, TypeError, ValueError):
        return None


def months(start: datetime, end: datetime) -> list[str]:
    out, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        if m not in (8, 9) or y == 2020:  # no games in August/September (except the 2020 bubble)
            out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def load() -> pd.DataFrame:
    if not GAMES.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(GAMES, dtype={"month": str})


def refresh(now: datetime | None = None, getter=http_get, verbose=True) -> pd.DataFrame:
    """Fetch months not cached yet, and every month from ten days ago to the end of the season."""
    now = now or datetime.now(timezone.utc)
    DIR.mkdir(parents=True, exist_ok=True)
    old = load()
    have = set(old.month.astype(str)) if len(old) else set()
    season_end = datetime(now.year + (now.month >= 9), 6, 30, tzinfo=timezone.utc)
    recent = (now - timedelta(days=10)).strftime("%Y%m")
    todo = [m for m in months(datetime(FIRST_SEASON - 1, 10, 1, tzinfo=timezone.utc), season_end)
            if m not in have or m >= recent]
    rows, n = [], 0
    for m in todo:
        d = getter(f"{BASE}/scoreboard?dates={m}&limit=1000")
        n += 1
        evs = [r for r in (parse_event(e) for e in (d or {}).get("events", [])) if r]
        for r in evs:
            r["month"] = m
        rows += evs
        time.sleep(0.1)
    fresh = pd.DataFrame(rows, columns=COLS)
    games = pd.concat([old[~old.month.astype(str).isin(todo)], fresh], ignore_index=True)
    games = games.drop_duplicates("event_id", keep="last").sort_values("date").reset_index(drop=True)
    games.to_csv(GAMES, index=False)
    if verbose:
        done = games[games.state == "post"]
        print(f"  NBA feed: {n} months fetched, {len(games)} games ({len(done)} played, "
              f"{int((games.state != 'post').sum())} to come)")
    return games


def synthetic(seed: int = 0) -> pd.DataFrame:
    """Four fake seasons of 30 teams for tests: strength differences, home advantage, back-to-backs."""
    import numpy as np

    rng = np.random.default_rng(seed)
    abbrs = sorted(EAST) + sorted(WEST)
    strength = rng.normal(0, 5, 30)
    rows, eid = [], 1
    for season in range(2023, 2028):
        start = datetime(season - 1, 10, 22, tzinfo=timezone.utc)
        strength = 0.7 * strength + rng.normal(0, 2.5, 30)
        for day in range(165):
            when = start + timedelta(days=day)
            teams = rng.permutation(30)[: 2 * rng.integers(3, 8)]
            for i in range(0, len(teams), 2):
                h, a = int(teams[i]), int(teams[i + 1])
                margin = strength[h] - strength[a] + 3 + rng.normal(0, 12)
                hs = int(round(112 + margin / 2)); as_ = int(round(112 - margin / 2))
                if hs == as_:
                    hs += 1
                played = season < 2027 or day < 60
                rows.append(dict(event_id=eid, date=when.strftime("%Y-%m-%dT00:30Z"), season=season, season_type=2,
                                 state="post" if played else "pre", neutral=False, home_id=h + 1, home=f"Team {abbrs[h]}",
                                 home_short=abbrs[h], home_abbr=abbrs[h], away_id=a + 1, away=f"Team {abbrs[a]}",
                                 away_short=abbrs[a], away_abbr=abbrs[a], home_score=hs if played else None,
                                 away_score=as_ if played else None, venue="Arena", city="City", note=None,
                                 month=when.strftime("%Y%m")))
                eid += 1
    return pd.DataFrame(rows, columns=COLS)
