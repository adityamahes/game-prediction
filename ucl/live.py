"""Live results and fixtures from ESPN's public scoreboard API (no key needed).

The Transfermarkt dataset is refreshed irregularly (the current copy stops in
June 2026), so this feed fills the gap and keeps everything current: finished
games are learned from, scheduled ones are predicted.

ESPN accepts one month per request (``dates=YYYYMM``) and caps a response at
100 events; a full month is then re-fetched day by day. Everything is cached
in ``state/live_events.csv`` so each run only re-downloads recent months.
"""
from __future__ import annotations

import calendar
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

from ucl.config import ESPN_LEAGUES, LIVE_EVENTS, STATE_DIR

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
LIVE_START = "2026-03"  # overlaps the Transfermarkt data, so teams can be matched by their results
EUROPEAN_SLUGS = [s for s in ESPN_LEAGUES if s.startswith("uefa")]
FULL_SEASON_SLUGS = ["eng.1", "esp.1"]  # leagues shown on the dashboard
COLUMNS = ["event_id", "slug", "competition_id", "date", "state", "stage", "neutral", "home_espn_id", "home_name",
           "away_espn_id", "away_name", "home_goals", "away_goals", "fetched_at"]


def http_get(url: str, retries: int = 2) -> dict:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (game-prediction)", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                return {"error": exc.code}
            if attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(1.5 * (attempt + 1))
    return {}


def parse_event(e: dict, slug: str) -> dict | None:
    try:
        comp = e["competitions"][0]
        home = next(c for c in comp["competitors"] if c.get("homeAway") == "home")
        away = next(c for c in comp["competitors"] if c.get("homeAway") == "away")
    except (KeyError, IndexError, StopIteration):
        return None
    state = e.get("status", {}).get("type", {}).get("state", "pre")
    completed = e.get("status", {}).get("type", {}).get("completed", False)
    if state == "post" and not completed:  # postponed / cancelled
        state = "cancelled"

    def goals(c):
        try:
            return float(c.get("score")) if state in ("post", "in") else None
        except (TypeError, ValueError):
            return None

    return dict(event_id=int(e["id"]), slug=slug, competition_id=ESPN_LEAGUES[slug], date=e.get("date"), state=state,
                stage=(e.get("season") or {}).get("slug", ""), neutral=bool(comp.get("neutralSite", False)),
                home_espn_id=int(home["team"]["id"]), home_name=home["team"].get("displayName", ""),
                away_espn_id=int(away["team"]["id"]), away_name=away["team"].get("displayName", ""),
                home_goals=goals(home), away_goals=goals(away))


def fetch_month(slug: str, year: int, month: int, getter=http_get) -> list[dict] | None:
    d = getter(f"{BASE}/{slug}/scoreboard?dates={year}{month:02d}")
    if "error" in d:
        return None
    events = d.get("events", [])
    if len(events) >= 100:  # truncated: go day by day
        events = []
        for day in range(1, calendar.monthrange(year, month)[1] + 1):
            events += getter(f"{BASE}/{slug}/scoreboard?dates={year}{month:02d}{day:02d}").get("events", [])
    rows = [parse_event(e, slug) for e in events]
    return [r for r in rows if r]


def months_between(start: str, end: datetime) -> list[tuple[int, int]]:
    y, m = map(int, start.split("-"))
    out = []
    while (y, m) <= (end.year, end.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def refresh(now: datetime | None = None, getter=http_get, start: str | None = None, verbose: bool = True) -> pd.DataFrame:
    """Update the cache: fetch months not yet cached, and always re-fetch recent and upcoming ones."""
    now = now or datetime.now(timezone.utc)
    start = start or LIVE_START
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_cached()
    done = set(zip(cache.slug, cache.month)) if len(cache) else set()
    log_path = STATE_DIR / "live_fetch_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    recent = now - timedelta(days=40)
    new_rows, stats = [], {"requests": 0, "events": 0, "failed": []}
    for slug in ESPN_LEAGUES:
        if slug in EUROPEAN_SLUGS:
            horizon = now + timedelta(days=75)
        elif slug in FULL_SEASON_SLUGS:  # the whole fixture list, so the league table can be simulated
            horizon = datetime(now.year + (now.month >= 7), 5, 31, tzinfo=timezone.utc)
        else:  # the next six weeks, so every club's fixture list (rest days, next game) is known
            horizon = now + timedelta(days=45)
        for y, m in months_between(start, horizon):
            key = f"{y}{m:02d}"
            month_end = datetime(y, m, calendar.monthrange(y, m)[1], tzinfo=timezone.utc)
            fetched = log.get(slug, {}).get(key)
            settled = fetched and datetime.fromisoformat(fetched) > month_end + timedelta(days=3)
            if (slug, key) in done and settled and month_end < recent:
                continue
            unsupported = log.get(slug, {}).get("unsupported")
            if unsupported and now - datetime.fromisoformat(unsupported) < timedelta(days=30):
                break
            rows = fetch_month(slug, y, m, getter)
            stats["requests"] += 1
            if rows is None:
                stats["failed"].append(f"{slug} {key}")
                if (y, m) == months_between(start, now)[0]:
                    log.setdefault(slug, {})["unsupported"] = now.isoformat()  # ESPN doesn't carry it; retry in 30 days
                    break
                continue
            for r in rows:
                r["month"] = key
            new_rows += rows
            stats["events"] += len(rows)
            log.setdefault(slug, {})[key] = now.isoformat()
            # replace this slug-month in the cache
            if len(cache):
                cache = cache[~((cache.slug == slug) & (cache.month == key))]
    fresh = pd.DataFrame(new_rows)
    if len(fresh):
        fresh["fetched_at"] = now.isoformat()
    cache = pd.concat([cache, fresh], ignore_index=True) if len(fresh) else cache
    if len(cache):
        cache = cache.drop_duplicates("event_id", keep="last").sort_values(["date", "event_id"])
        cache.to_csv(LIVE_EVENTS, index=False)
    log_path.write_text(json.dumps(log, indent=1, sort_keys=True))
    if verbose:
        print(f"  live feed: {stats['requests']} requests, {stats['events']} events refreshed, "
              f"{len(cache)} cached in total" + (f"; no data for {len(stats['failed'])} league-months" if stats["failed"] else ""))
    return cache


def load_cached() -> pd.DataFrame:
    if not LIVE_EVENTS.exists():
        return pd.DataFrame(columns=COLUMNS + ["month"])
    df = pd.read_csv(LIVE_EVENTS, dtype={"month": str})
    return df


def stage_to_round(stage: str) -> str:
    s = (stage or "").lower()
    if "semi" in s:
        return "Semi-Finals"
    if "quarter" in s:
        return "Quarter-Finals"
    if "16" in s:
        return "last 16"
    if "playoff" in s or "play-off" in s or "knockout" in s:
        return "intermediate stage"
    if "final" in s:
        return "Final"
    if "league" in s or "group" in s:
        return "Group Stage"
    return stage or ""
