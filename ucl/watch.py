"""Exit 0 while a game on the dashboard is about to start, is being played or has only just ended
(so the workflow should run again soon); exit 1 otherwise.

    python -m ucl.watch

GitHub drops many scheduled runs at busy times, so on match days the learning workflow re-triggers
itself through this check instead of relying on the hourly schedule alone.
"""
from __future__ import annotations

import sys

import pandas as pd

from ucl import live

WATCHED = {"uefa.champions", "eng.1", "esp.1"}


def busy(now: pd.Timestamp | None = None, before_h: float = 2.0, after_h: float = 3.0) -> list[str]:
    now = now or pd.Timestamp.now(tz="UTC")
    ev = live.load_cached()
    if not len(ev):
        ev = pd.DataFrame(columns=["slug", "date", "state", "home_name", "away_name"])
    ev = ev[ev.slug.isin(WATCHED)].assign(when=pd.to_datetime(ev.date, utc=True))
    # kicking off soon (line-ups), or kicked off within the last few hours and not known to be over yet
    soon = ev[(ev.state == "pre") & (ev.when <= now + pd.Timedelta(hours=before_h)) & (ev.when >= now - pd.Timedelta(hours=after_h))]
    playing = ev[(ev.state == "in") & (ev.when >= now - pd.Timedelta(hours=4))]  # never loop on an abandoned game
    out = [f"{r.home_name} v {r.away_name} ({r.state}, {r.when:%H:%M} UTC)" for r in pd.concat([soon, playing]).itertuples()]
    try:  # NBA
        from nba.data import load
        g = load()
        if len(g):
            g = g.assign(when=pd.to_datetime(g.date, utc=True))
            near = g[(g.state != "post") & (g.when <= now + pd.Timedelta(hours=before_h))
                     & (g.when >= now - pd.Timedelta(hours=4))]
            out += [f"{r.away} @ {r.home} ({r.state}, {r.when:%H:%M} UTC)" for r in near.itertuples()]
    except Exception:
        pass
    return out


if __name__ == "__main__":
    games = busy()
    for g in games:
        print(" ", g)
    print("games on: run again soon" if games else "nothing on: wait for the schedule")
    sys.exit(0 if games else 1)
