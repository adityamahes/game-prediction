"""Starting line-ups and best-known players for the games on the dashboard.

From ESPN's public API (no key):
  - each team's XI from its most recent finished game (any competition in the feed),
  - the confirmed XI once it is published (about an hour before kickoff),
  - the current squad, whose players are ranked by Transfermarkt market value to
    pick the names most people would recognise.

Kept in state/lineups.json; a team is only re-fetched after it has played again,
a squad once a week, so a normal run makes a handful of requests.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone

import pandas as pd

from ucl import live
from ucl.config import STATE_DIR

CACHE = STATE_DIR / "lineups.json"
GAME_URL = "https://www.espn.com/soccer/match/_/gameId/{}"


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", s.replace("-", " ")).strip()


def _athlete(entry: dict) -> dict:
    a = entry.get("athlete") or {}
    pos = entry.get("position") or a.get("position") or {}
    name = a.get("displayName") or a.get("fullName") or ""
    short = a.get("lastName") or a.get("shortName") or name.split(" ")[-1]
    return dict(name=name, short=short, pos=pos.get("abbreviation", ""), jersey=str(entry.get("jersey") or a.get("jersey") or ""),
                place=int(entry.get("formationPlace") or 99))


def parse_summary(d: dict) -> dict[str, dict]:
    """team id -> {formation, starters} from a match summary (empty if line-ups are not out yet)."""
    out = {}
    for side in d.get("rosters") or []:
        tid = str((side.get("team") or {}).get("id", ""))
        starters = [_athlete(e) for e in side.get("roster") or [] if e.get("starter")]
        if tid and len(starters) >= 11:
            starters.sort(key=lambda x: x["place"])
            out[tid] = dict(formation=side.get("formation") or "", starters=starters[:11])
    return out


def parse_roster(d: dict) -> list[str]:
    athletes = d.get("athletes") or []
    if athletes and isinstance(athletes[0], dict) and "items" in athletes[0]:  # grouped by position
        athletes = [a for g in athletes for a in g.get("items", [])]
    return [a.get("displayName") or a.get("fullName") for a in athletes if a.get("displayName") or a.get("fullName")]


def value_index(synthetic=None) -> dict[str, float]:
    from common.data import load

    p = load("players", synthetic)[["name", "market_value_in_eur"]].dropna()
    p["k"] = p.name.map(norm)
    return p.groupby("k").market_value_in_eur.max().to_dict()


def known(names: list[str], values: dict[str, float], k: int = 3) -> list[dict]:
    seen, out = set(), []
    for n in names:
        v = values.get(norm(n))
        if v and n not in seen:
            seen.add(n)
            out.append(dict(name=n, value=float(v)))
    return sorted(out, key=lambda x: -x["value"])[:k]


def rounds(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split fixtures (in date order) into rounds: a new round starts when a club would play twice,
    or after a gap of more than 4 days."""
    if df is None or not len(df):
        return []
    df = df.sort_values([c for c in ("date", "kickoff") if c in df])
    out, cur, seen, start = [], [], set(), None
    for i, r in zip(df.index, df.itertuples()):
        d = pd.Timestamp(r.date)
        h, a = getattr(r, "home_club_id", getattr(r, "home", None)), getattr(r, "away_club_id", getattr(r, "away", None))
        clash = h in seen or a in seen
        if cur and (clash or (d - start).days > 4):
            out.append(df.loc[cur])
            cur, seen = [], set()
        if not cur:
            start = d
        cur.append(i)
        seen |= {h, a}
    if cur:
        out.append(df.loc[cur])
    return out


def shown_games(frames: list[pd.DataFrame], weeks: int = 2) -> pd.DataFrame:
    """The games the dashboard shows: the next ``weeks`` rounds of each competition."""
    parts = [g for f in frames for g in rounds(f)[:weeks]]
    return pd.concat(parts) if parts else pd.DataFrame()


def update(games: pd.DataFrame, now: datetime | None = None, getter=live.http_get, synthetic=None, pause=0.15) -> dict:
    """``games``: predictions-like rows (game_id = -ESPN event id) for the games on the dashboard."""
    now = now or datetime.now(timezone.utc)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    teams, gcache = cache.setdefault("teams", {}), cache.setdefault("games", {})
    ev = live.load_cached()
    if not len(ev) or not len(games):
        return cache
    ev = ev.assign(when=pd.to_datetime(ev.date, utc=True))
    by_id = ev.set_index("event_id")
    values = None
    n_req = 0

    def get(url):
        nonlocal n_req
        n_req += 1
        time.sleep(pause)
        return getter(url)

    done = ev[ev.state == "post"].sort_values("when")
    for gid in games.game_id:
        eid = -int(gid)
        if eid <= 0 or eid not in by_id.index:
            continue
        e = by_id.loc[eid]
        kick = e.when.to_pydatetime()
        g = gcache.setdefault(str(eid), {})
        g.update(slug=e.slug, home=str(e.home_espn_id), away=str(e.away_espn_id), kickoff=kick.isoformat())
        # confirmed line-ups: from 3 hours before kickoff until the game is over
        if kick - timedelta(hours=3) <= now <= kick + timedelta(hours=3) and not g.get("confirmed"):
            xi = parse_summary(get(f"{live.BASE}/{e.slug}/summary?event={eid}"))
            if xi:
                g["confirmed"] = xi
        for tid in (str(e.home_espn_id), str(e.away_espn_id)):
            t = teams.setdefault(tid, {})
            mine = done[(done.home_espn_id.astype(str) == tid) | (done.away_espn_id.astype(str) == tid)]
            if len(mine):
                last = mine.iloc[-1]
                if t.get("last_event") != int(last.event_id):
                    xi = parse_summary(get(f"{live.BASE}/{last.slug}/summary?event={int(last.event_id)}")).get(tid)
                    home = str(last.home_espn_id) == tid
                    t.update(last_event=int(last.event_id), last_xi=xi, last_date=last.when.date().isoformat(),
                             last_vs=last.away_name if home else last.home_name,
                             last_score=f"{int(last.home_goals)}-{int(last.away_goals)}" if home
                             else f"{int(last.away_goals)}-{int(last.home_goals)}")
            stale = not t.get("roster_at") or now - datetime.fromisoformat(t["roster_at"]) > timedelta(days=7)
            if stale:
                squad = parse_roster(get(f"{live.BASE}/{e.slug}/teams/{tid}/roster"))
                if values is None:
                    try:
                        values = value_index(synthetic)
                    except Exception as exc:
                        print(f"  (no Transfermarkt values for line-ups: {exc})")
                        values = {}
                names = squad or [p["name"] for p in (t.get("last_xi") or {}).get("starters", [])]
                t.update(known=known(names, values), squad_size=len(squad), roster_at=now.isoformat())
    keep = {str(-int(g)) for g in games.game_id}
    cache["games"] = {k: v for k, v in gcache.items() if k in keep}
    cache["updated"] = now.isoformat()
    CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    print(f"  line-ups: {n_req} requests, {sum(1 for t in teams.values() if t.get('last_xi'))} teams with a recent XI, "
          f"{sum(1 for g in cache['games'].values() if g.get('confirmed'))} games with confirmed XIs")
    return cache
