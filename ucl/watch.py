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
        return []
    ev = ev[ev.slug.isin(WATCHED)].assign(when=pd.to_datetime(ev.date, utc=True))
    # kicking off soon (line-ups), or kicked off within the last few hours and not known to be over yet
    soon = ev[(ev.state == "pre") & (ev.when <= now + pd.Timedelta(hours=before_h)) & (ev.when >= now - pd.Timedelta(hours=after_h))]
    playing = ev[(ev.state == "in") & (ev.when >= now - pd.Timedelta(hours=4))]  # never loop on an abandoned game
    return [f"{r.home_name} v {r.away_name} ({r.state}, {r.when:%H:%M} UTC)" for r in pd.concat([soon, playing]).itertuples()]


if __name__ == "__main__":
    games = busy()
    for g in games:
        print(" ", g)
    print("games on: run again soon" if games else "nothing on: wait for the schedule")
    sys.exit(0 if games else 1)
