"""The NBA learning run: refresh results, score what was predicted, retrain, predict the next week,
simulate the rest of the season, and build the team sheets for the dashboard.

    python -m nba               # normal run (also part of every learning workflow run)
    python -m nba --tune        # re-pick the model with walk-forward backtests
    python -m nba --synthetic   # offline, on made-up seasons
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from nba import data as D
from nba import engine as E

LEDGER = D.DIR / "ledger.csv"
PREDS = D.DIR / "predictions.csv"
SIM = D.DIR / "simulation.csv"
SHEETS = D.DIR / "sheets.json"
RUN = D.DIR / "run.json"
LEDGER_COLS = ["event_id", "date", "season", "home_id", "away_id", "home", "away", "p_home", "raw_home", "elo_home",
               "exp_margin", "model", "first_predicted_at", "predicted_at", "status", "home_score", "away_score",
               "home_win", "correct", "log_loss", "elo_log_loss"]


def _ll(p, y):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(-np.log(p if y else 1 - p))


def predict_rows(rows, model, mm, cal, names, when, label):
    raw = model.proba(rows)
    return pd.DataFrame(dict(event_id=rows.event_id.values, date=rows.date.values, season=rows.season.values,
                             home_id=rows.home_id.values, away_id=rows.away_id.values,
                             home=rows.home_id.map(names).values, away=rows.away_id.map(names).values,
                             p_home=E.calibrate(raw, cal), raw_home=raw, elo_home=rows.elo_prob.values,
                             exp_margin=mm.expected_margin(rows), model=label, predicted_at=when, status="open"))


def backfill(feats, cfg, names, ledger, season):
    done = feats[(feats.season == season) & feats.home_win.notna() & ~feats.event_id.isin(ledger.event_id)]
    if not len(done):
        return ledger
    start, parts = done.date.min().normalize(), []
    while start <= done.date.max():
        end = start + pd.Timedelta(days=7)
        todo = done[(done.date >= start) & (done.date < end)]
        if len(todo):
            model, mm, _ = E.train(feats, cfg, start, season - cfg["lookback"])
            when = (start - pd.Timedelta(hours=1)).isoformat()
            parts.append(predict_rows(todo, model, mm, cfg.get("calibration"), names, when, cfg["model"] + " (backfilled)")
                         .assign(first_predicted_at=when))
        start = end
    if parts:
        ledger = pd.concat([ledger, *parts], ignore_index=True)
        print(f"  NBA: backfilled {sum(map(len, parts))} predictions over {len(parts)} weeks")
    return ledger


def score(ledger, feats):
    done = feats[feats.home_win.notna()].set_index("event_id")
    open_ = ledger.status.eq("open") & ledger.event_id.isin(done.index)
    for i in ledger.index[open_]:
        g = done.loc[ledger.at[i, "event_id"]]
        y = int(g.home_win)
        p, pe = float(ledger.at[i, "p_home"]), float(ledger.at[i, "elo_home"])
        ledger.loc[i, ["home_score", "away_score", "home_win", "status"]] = [g.home_score, g.away_score, y, "scored"]
        ledger.at[i, "correct"] = float((p > 0.5) == y)
        ledger.at[i, "log_loss"] = _ll(p, y)
        ledger.at[i, "elo_log_loss"] = _ll(pe, y)
    return ledger, int(open_.sum())


# ------------------------------------------------------------------ team sheets
def team_sheet(games, team, when, ratings_rank, sim_row):
    g = games[((games.home_id == team) | (games.away_id == team))].copy()
    g["when"] = pd.to_datetime(g.date, utc=True)
    season = int(g.season.max())
    past = g[(g.state == "post") & (g.when < when)].sort_values("when")
    cur = past[past.season == season]
    reg = cur[cur.season_type == 2]
    out = {}
    def res(r):
        home = r.home_id == team
        pf, pa = (r.home_score, r.away_score) if home else (r.away_score, r.home_score)
        return home, pf, pa
    if len(reg):
        w = sum(res(r)[1] > res(r)[2] for r in reg.itertuples())
        out["record"] = f"{w}-{len(reg) - w}"
        hm = [res(r) for r in reg.itertuples() if r.home_id == team]
        aw = [res(r) for r in reg.itertuples() if r.away_id == team]
        out["home_rec"] = f"{sum(p > q for _, p, q in hm)}-{sum(p < q for _, p, q in hm)}"
        out["road_rec"] = f"{sum(p > q for _, p, q in aw)}-{sum(p < q for _, p, q in aw)}"
        pts = [res(r) for r in reg.itertuples()]
        out["ppg"] = round(float(np.mean([p for _, p, _ in pts])), 1)
        out["opp_ppg"] = round(float(np.mean([q for _, _, q in pts])), 1)
    if len(cur):
        l10 = [res(r) for r in cur.tail(10).itertuples()]
        out["l10"] = dict(w=sum(p > q for _, p, q in l10), l=sum(p < q for _, p, q in l10),
                          margin=round(float(np.mean([p - q for _, p, q in l10])), 1))
        streak, last = 0, None
        for _, p, q in reversed([res(r) for r in cur.itertuples()]):
            r_ = "W" if p > q else "L"
            if last in (None, r_):
                streak += 1; last = r_
            else:
                break
        out["streak"] = f"{last}{streak}"
        out["form"] = []
        for r in cur.tail(5).itertuples():
            home, p, q = res(r)
            out["form"].append(dict(r="W" if p > q else "L", s=f"{int(p)}-{int(q)}", ha="H" if home else "A",
                                    opp=r.away_short if home else r.home_short, d=str((r.when - pd.Timedelta(hours=6)).date())))  # US calendar day
    before = g[g.when < when]
    if len(before):
        rest = (when - before.when.max()).total_seconds() / 86400
        out["rest"] = round(rest)
        out["b2b"] = bool(rest < 1.6)
    nxt = g[g.when > when + pd.Timedelta(hours=3)].sort_values("when")
    if len(nxt):
        r = nxt.iloc[0]
        home = r.home_id == team
        out["next"] = dict(opp=r.away_short if home else r.home_short, ha="H" if home else "A", d=str(r.when.date()))
    if sim_row is not None:
        out["conf"] = sim_row["conference"]
        out["conf_rank"] = int(sim_row["rank"])
        out["elo"] = int(sim_row["elo"])
    out["elo_rank"] = ratings_rank.get(team)
    return out


def parse_summary(d: dict) -> dict:
    out: dict = {}
    for side in d.get("injuries") or []:
        tid = str((side.get("team") or {}).get("id", ""))
        lst = []
        for i in side.get("injuries") or []:
            a = i.get("athlete") or {}
            if a.get("displayName"):
                det = i.get("details") or {}
                lst.append(dict(name=a["displayName"], status=i.get("status") or (i.get("type") or {}).get("description", ""),
                                what=det.get("type") or det.get("detail") or ""))
        out.setdefault("teams", {}).setdefault(tid, {})["injuries"] = lst
    for side in d.get("leaders") or []:
        tid = str((side.get("team") or {}).get("id", ""))
        ls = []
        for cat in side.get("leaders") or []:
            top = (cat.get("leaders") or [None])[0]
            if top and (top.get("athlete") or {}).get("displayName") and cat.get("name") in ("points", "rebounds", "assists",
                                                                                               "pointsPerGame", "reboundsPerGame",
                                                                                               "assistsPerGame"):
                ls.append(dict(cat=re.sub("PerGame", "", cat["name"]), name=top["athlete"]["displayName"],
                               value=top.get("displayValue", "")))
        if ls:
            out.setdefault("teams", {}).setdefault(tid, {})["leaders"] = ls
    v = (d.get("gameInfo") or {}).get("venue") or {}
    if v.get("fullName"):
        out["venue"] = v["fullName"] + (f", {v['address']['city']}" if (v.get("address") or {}).get("city") else "")
    return out


def sheets(games, preds, sim, ratings, now, fetch=True):
    from ucl.live import http_get

    getter = http_get if fetch else None
    cache = json.loads(SHEETS.read_text()) if SHEETS.exists() else {}
    act = {t: r for t, r in ratings.items() if t in set(games[games.season == games.season.max()].home_id)}
    rank = {t: i + 1 for i, t in enumerate(sorted(act, key=lambda t: -act[t]))}
    srows = {}
    if len(sim):
        s = sim.copy()
        s["rank"] = s.groupby("conference").exp_wins.rank(ascending=False, method="first")
        cur = s.sort_values(["wins"], ascending=False)
        cur["rank"] = cur.groupby("conference").wins.rank(ascending=False, method="first")
        srows = {r.team_id: dict(conference=r.conference, rank=r.rank, elo=r.elo) for r in cur.itertuples()}
    out = dict(games={}, updated=now.isoformat())
    n_req = 0
    for r in preds.itertuples():
        when = pd.Timestamp(r.date)
        when = when.tz_localize("UTC") if when.tzinfo is None else when
        g = dict(home=team_sheet(games, r.home_id, when, rank, srows.get(r.home_id)),
                 away=team_sheet(games, r.away_id, when, rank, srows.get(r.away_id)))
        old = cache.get("games", {}).get(str(r.event_id), {})
        pre = old.get("pre")
        fetched = old.get("pre_at")
        soon = when - pd.Timedelta(hours=30) <= now
        if getter and (not fetched or (soon and now - pd.Timestamp(fetched) > pd.Timedelta(hours=1))
                       or now - pd.Timestamp(fetched) > pd.Timedelta(hours=12)) and n_req < 80:
            d = getter(f"{D.BASE}/summary?event={int(r.event_id)}")
            n_req += 1
            time.sleep(0.1)
            if d and "error" not in d:
                pre, fetched = parse_summary(d), now.isoformat()
        g.update(pre=pre, pre_at=fetched)
        out["games"][str(r.event_id)] = g
    SHEETS.write_text(json.dumps(out, indent=0, default=str))
    print(f"  NBA team sheets: {len(out['games'])} games, {n_req} ESPN summaries")


# ------------------------------------------------------------------ the run
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--sims", type=int, default=5000)
    args = ap.parse_args(argv)
    D.DIR.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    if args.synthetic:
        games = D.synthetic()
        now = pd.to_datetime(games[games.state == "pre"].date, utc=True).min() - pd.Timedelta(hours=6)
    elif args.no_refresh:
        games = D.load()
    else:
        games = D.refresh()
    feats, ratings = E.build(games)
    names = dict(zip(games.home_id, games.home)) | dict(zip(games.away_id, games.away))
    cfg = E.load_config()
    if args.tune or cfg is None or set(cfg.get("features", [])) != set(E.FEATURES):
        cfg = E.tune(feats)
    season = int(feats.season.max())
    ledger = pd.read_csv(LEDGER, parse_dates=["date"]) if LEDGER.exists() else pd.DataFrame(columns=LEDGER_COLS)
    if len(ledger):
        ledger["date"] = pd.to_datetime(ledger.date, utc=True)
    ledger = backfill(feats, cfg, names, ledger, season)
    ledger, n_scored = score(ledger, feats)
    model, mm, n_train = E.train(feats, cfg, now + pd.Timedelta(minutes=1), season - cfg["lookback"])
    up = feats[feats.home_win.isna() & (feats.date >= now - pd.Timedelta(hours=4))
               & (feats.date <= now + pd.Timedelta(days=7))]
    live = set(games[games.state == "in"].event_id)
    preds = predict_rows(up, model, mm, cfg.get("calibration"), names, now.isoformat(), cfg["model"])
    if len(preds):
        preds["live"] = preds.event_id.isin(live)
        preds.to_csv(PREDS, index=False)
        frozen = set(ledger.loc[ledger.status != "open", "event_id"]) | live | set(
            preds.loc[pd.to_datetime(preds.date, utc=True) <= now, "event_id"])  # never change a call after tip-off
        upd = preds[~preds.event_id.isin(frozen)].drop(columns=["live"])
        first = ledger.set_index("event_id").first_predicted_at.to_dict() if len(ledger) else {}
        upd = upd.assign(first_predicted_at=[first.get(e, now.isoformat()) for e in upd.event_id])
        ledger = pd.concat([ledger[~ledger.event_id.isin(upd.event_id)], upd], ignore_index=True)
    ledger.reindex(columns=LEDGER_COLS).sort_values(["date", "event_id"]).to_csv(LEDGER, index=False)
    sim = E.simulate(feats, games, model, cfg.get("calibration"), ratings, n=args.sims)
    sim.to_csv(SIM, index=False)
    sheets(games, preds, sim, ratings, now, fetch=not (args.synthetic or args.no_refresh))
    RUN.write_text(json.dumps(dict(model=cfg["model"], trained_on=n_train, season=season, predicted=len(preds),
                                   scored_now=n_scored, remaining=int(sim.remaining.iloc[0]) if len(sim) else 0,
                                   sims=args.sims, updated=now.isoformat()), indent=1))
    print(f"  NBA: {cfg['model']} on {n_train} games; {len(preds)} upcoming predicted, {n_scored} newly scored; "
          f"{int(sim.remaining.iloc[0]) if len(sim) else 0} regular-season games left to simulate")


if __name__ == "__main__":
    main()
