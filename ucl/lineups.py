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


def _american(x) -> float | None:
    try:
        x = float(str(x).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if x == 0:
        return None
    return 100 / (x + 100) if x > 0 else -x / (-x + 100)


def _stat(stats, *names):
    for s in stats or []:
        if s.get("name") in names or s.get("type") in names or s.get("abbreviation") in names:
            return s.get("value", s.get("displayValue"))
    return None


def parse_prematch(d: dict) -> dict:
    """Venue, bookmaker odds, standings, form, top scorers and team stats from a match summary."""
    out: dict = {}
    v = (d.get("gameInfo") or {}).get("venue") or {}
    if v.get("fullName"):
        out["venue"] = v["fullName"]
        city = (v.get("address") or {}).get("city")
        if city:
            out["city"] = city
    for pc in d.get("pickcenter") or d.get("odds") or []:
        h = _american((pc.get("homeTeamOdds") or {}).get("moneyLine"))
        a = _american((pc.get("awayTeamOdds") or {}).get("moneyLine"))
        x = _american((pc.get("drawOdds") or {}).get("moneyLine"))
        if h and a and x:
            tot = h + a + x  # strip the bookmaker's margin
            out["odds"] = dict(provider=(pc.get("provider") or {}).get("name", ""), h=round(h / tot, 3),
                               d=round(x / tot, 3), a=round(a / tot, 3), ou=pc.get("overUnder"))
            break
    teams: dict = {}
    try:
        comp = d["header"]["competitions"][0]
        for c in comp.get("competitors", []):
            tid = str(c.get("id") or (c.get("team") or {}).get("id", ""))
            t = teams.setdefault(tid, {})
            if c.get("form"):
                t["form"] = c["form"]
            rec = c.get("record")
            if isinstance(rec, list) and rec:
                t["record"] = rec[0].get("summary") or rec[0].get("displayValue")
    except (KeyError, IndexError, TypeError):
        pass
    try:
        for grp in (d.get("standings") or {}).get("groups", []):
            entries = (grp.get("standings") or {}).get("entries", [])
            for e in entries:
                tid = str(e.get("id") or (e.get("team") if isinstance(e.get("team"), dict) else {}).get("id", "") or "")
                if not tid:
                    continue
                st = e.get("stats", [])
                rank, pts = _stat(st, "rank"), _stat(st, "points")
                if rank is not None:
                    teams.setdefault(tid, {})["standing"] = dict(
                        rank=int(float(rank)), pts=int(float(pts)) if pts is not None else None, of=len(entries),
                        group=grp.get("header") or grp.get("name") or "")
    except (AttributeError, TypeError, ValueError):
        pass
    for side in d.get("leaders") or []:
        tid = str((side.get("team") or {}).get("id", ""))
        for cat in side.get("leaders") or []:
            key = {"goalsLeaders": "goals", "assistsLeaders": "assists"}.get(cat.get("name"))
            top = (cat.get("leaders") or [None])[0]
            if key and top and (top.get("athlete") or {}).get("displayName"):
                m = re.search(r"(Goals|Assists):\s*(\d+)", top.get("displayValue", ""))
                teams.setdefault(tid, {})[key] = dict(name=top["athlete"]["displayName"],
                                                      n=int(m.group(2)) if m else top.get("value"))
    for side in (d.get("boxscore") or {}).get("teams") or []:
        tid = str((side.get("team") or {}).get("id", ""))
        st = {s.get("label") or s.get("name"): s.get("displayValue") for s in side.get("statistics") or []}
        if st:
            teams.setdefault(tid, {})["stats"] = st
    if teams:
        out["teams"] = teams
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
    sample_shown = False
    for gid in games.game_id:
        eid = -int(gid)
        if eid <= 0 or eid not in by_id.index:
            continue
        e = by_id.loc[eid]
        kick = e.when.to_pydatetime()
        g = gcache.setdefault(str(eid), {})
        g.update(slug=e.slug, home=str(e.home_espn_id), away=str(e.away_espn_id), kickoff=kick.isoformat())
        # the match summary: venue, odds, standings, scorers; refreshed every 6 hours, every run on match day,
        # and it carries the confirmed line-ups once they are out (about an hour before kickoff)
        fetched = g.get("pre_at")
        due = (not fetched or now - datetime.fromisoformat(fetched) > timedelta(hours=6)
               or (kick - timedelta(hours=24) <= now <= kick + timedelta(hours=3)))
        if due and not g.get("confirmed"):
            d = get(f"{live.BASE}/{e.slug}/summary?event={eid}")
            if d and "error" not in d:
                pre = parse_prematch(d)
                if pre.get("teams"):  # the standings list every club; keep the two playing
                    pre["teams"] = {k: v for k, v in pre["teams"].items() if k in (str(e.home_espn_id), str(e.away_espn_id))}
                if pre:
                    g["pre"] = pre
                elif not sample_shown:
                    sample_shown = True
                    print("  (match summary had none of the expected fields; keys: " + ", ".join(list(d)[:20]) + ")")
                g["pre_at"] = now.isoformat()
                if kick - timedelta(hours=3) <= now:
                    xi = parse_summary(d)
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
            stale = (not t.get("roster_at") or now - datetime.fromisoformat(t["roster_at"]) > timedelta(days=7)
                     or "squad_value" not in t)
            if stale:
                squad = parse_roster(get(f"{live.BASE}/{e.slug}/teams/{tid}/roster"))
                if values is None:
                    try:
                        values = value_index(synthetic)
                    except Exception as exc:
                        print(f"  (no Transfermarkt values for line-ups: {exc})")
                        values = {}
                names = squad or [p["name"] for p in (t.get("last_xi") or {}).get("starters", [])]
                vals = [values.get(norm(n)) for n in names]
                vals = [v for v in vals if v]
                t.update(known=known(names, values), squad_size=len(squad), roster_at=now.isoformat(),
                         squad_value=float(sum(vals)), squad_valued=len(vals))
    keep = {str(-int(g)) for g in games.game_id}
    cache["games"] = {k: v for k, v in gcache.items() if k in keep}
    cache["updated"] = now.isoformat()
    CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    print(f"  line-ups: {n_req} requests, {sum(1 for t in teams.values() if t.get('last_xi'))} teams with a recent XI, "
          f"{sum(1 for g in cache['games'].values() if g.get('confirmed'))} games with confirmed XIs, "
          f"{sum(1 for g in cache['games'].values() if g.get('pre'))} with match info")
    return cache
