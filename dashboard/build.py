"""Build the dashboard (site/index.html) from what the learning loop saved in state/.

    python -m dashboard.build

One self-contained page, no server: the data is embedded in the HTML, and the
learning workflow rebuilds and republishes it to GitHub Pages after every run.

Three tabs (Champions League, Premier League, La Liga) that slide sideways.
Each match is drawn as a balance: 100 dots, one per percent, piled on a beam
that tips toward the side the model favours; beside each club, its starting XI
and best-known players. The season simulation is a crowd of 1,000 dots that
sorts itself into the clubs that win as you scroll. Every section has a
developer note with the model behind it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from common.data import ROOT
from dashboard import specs
from ucl.config import STATE_DIR
from ucl.leagues import LEAGUES
from ucl.lineups import rounds

SITE = ROOT / "site"
REPO = "https://github.com/adityamahes/game-prediction"
GAME_URL = "https://www.espn.com/soccer/match/_/gameId/{}"


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _num(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else round(x, nd)


def team_info(tid, side: str, club_id, date: str, lineups: dict, gc: dict, facts: dict) -> dict | None:
    """Everything shown beside a club: where it plays, standing, form, record at home or away,
    goal trends, scorers, strength, rest, next game, XI and best-known players."""
    out = {"ha": side}
    t = lineups.get("teams", {}).get(str(tid), {}) if tid else {}
    xi = (gc.get("confirmed") or {}).get(str(tid)) if tid else None
    if xi:
        out["xi"] = dict(kind="confirmed", formation=xi.get("formation"), players=[p["short"] for p in xi["starters"]])
    elif t.get("last_xi"):
        x = t["last_xi"]
        out["xi"] = dict(kind="last", formation=x.get("formation"), players=[p["short"] for p in x["starters"]],
                         vs=t.get("last_vs"), score=t.get("last_score"), date=t.get("last_date"))
    if t.get("known"):
        out["known"] = [dict(name=k["name"], value=k["value"]) for k in t["known"]]
    if t.get("squad_value"):
        out["value"] = t["squad_value"]
    pre = gc.get("pre") or {}
    pt = (pre.get("teams") or {}).get(str(tid), {}) if tid else {}
    for k in ("standing", "goals", "assists", "form", "record", "stats"):
        if pt.get(k):
            out["espn_" + k if k in ("form", "record") else k] = pt[k]
    if side == "home" and pre.get("venue"):
        out["venue"] = pre["venue"] + (f", {pre['city']}" if pre.get("city") else "")
    f = (facts.get("clubs") or {}).get(f"{int(club_id)}@{date}") if club_id is not None else None
    if f:
        for k in ("form", "l10", "league", "next", "elo", "elo_rank", "elo_of", "last_date", "season"):
            if f.get(k) is not None:
                out[k] = f[k]
        out["rec"] = f.get(side)
    return out if len(out) > 1 else None


def weeks(preds: pd.DataFrame, label_for, lineups: dict, facts: dict | None = None) -> list[dict]:
    """The next two rounds of upcoming games (a round ends when a club would play twice)."""
    if not len(preds):
        return []
    groups = [list(g.itertuples()) for g in rounds(preds)]
    games_cache = lineups.get("games", {})
    facts = facts or {}
    out = []
    for i, g in enumerate(groups[:2]):
        rows = []
        for r in g:
            eid = -int(r.game_id) if int(r.game_id) < 0 else None
            gc = games_cache.get(str(eid), {}) if eid else {}
            kick = getattr(r, "kickoff", None)
            rows.append(dict(
                date=str(r.date)[:10], kickoff=(str(kick).replace(" ", "T") + "Z") if isinstance(kick, str) else None,
                home=r.home, away=r.away, h=round(r.p_home, 3), d=round(r.p_draw, 3), a=round(r.p_away, 3),
                score=getattr(r, "likely_score", ""),
                xg=[_num(getattr(r, "xg_home", 0), 1), _num(getattr(r, "xg_away", 0), 1)],
                live=bool(getattr(r, "live", False)), url=GAME_URL.format(eid) if eid else None,
                hi=team_info(gc.get("home"), "home", getattr(r, "home_club_id", None), str(r.date)[:10], lineups, gc, facts),
                ai=team_info(gc.get("away"), "away", getattr(r, "away_club_id", None), str(r.date)[:10], lineups, gc, facts),
                odds=(gc.get("pre") or {}).get("odds"), h2h=(facts.get("games") or {}).get(str(int(r.game_id)))))
        out.append(dict(label=label_for(g[0], i), games=rows))
    return out


def record(ledger: pd.DataFrame) -> dict | None:
    s = ledger[ledger.status == "scored"].copy() if len(ledger) else pd.DataFrame()
    if not len(s):
        return None
    s["date"] = pd.to_datetime(s.date)
    last = s.date.max()
    s = s[s.date >= pd.Timestamp(last.year if last.month >= 7 else last.year - 1, 7, 1)].sort_values(["date", "game_id"])
    s["p_actual"] = [row[["p_home", "p_draw", "p_away"]].values[int(row.result)] for _, row in s.iterrows()]
    live = s[~s.model.astype(str).str.contains("backfilled")] if "model" in s else s
    return dict(
        n=int(len(s)), right=int(s.correct.sum()), live=int(len(live)),
        log_loss=_num(s.log_loss.mean()), elo_log_loss=_num(s.elo_log_loss.mean()) if "elo_log_loss" in s else None,
        games=[dict(d=str(r.date.date()), ok=bool(r.correct), p=round(r.p_actual, 2),
                    t=f"{r.home} {int(r.home_goals)}-{int(r.away_goals)} {r.away}") for r in s.itertuples()],
        misses=[dict(d=str(r.date.date()), home=r.home, away=r.away, score=f"{int(r.home_goals)}–{int(r.away_goals)}",
                     p=round(r.p_actual, 3)) for r in s.nsmallest(4, "p_actual").itertuples()])


def crowd(sim: pd.DataFrame, col: str) -> dict | None:
    if not len(sim) or col not in sim:
        return None
    top = sim.sort_values(col, ascending=False)
    k = max(3, min(8, int((top[col] >= 0.005).sum())))
    lead = top.head(k)
    return dict(clubs=[dict(club=r.club, win=round(getattr(r, col), 4), elo=int(_num(getattr(r, "elo", 0), 0) or 0),
                            pts=int(r.points) if hasattr(r, "points") and r.points == r.points else None)
                       for r in lead.itertuples()],
                rest=round(float(top.iloc[k:][col].sum()), 4), rest_n=int(len(top) - k))


def ucl(lineups: dict, facts: dict) -> dict:
    preds = _csv(STATE_DIR / "predictions.csv")
    sim = _csv(STATE_DIR / "season_simulation.csv")
    ledger = _csv(STATE_DIR / "ledger.csv")
    cfg = _json(STATE_DIR / "model_config.json")
    run = _json(STATE_DIR / "run.json")
    bt = _json(STATE_DIR / "backtest.json")
    played = 0
    if len(ledger) and "round" in ledger:
        s = ledger[ledger.status == "scored"]
        if len(s):
            last = pd.to_datetime(s.date).max()
            s = s[pd.to_datetime(s.date) >= pd.Timestamp(last.year if last.month >= 7 else last.year - 1, 7, 1)]
            played = int(s["round"].astype(str).str.contains("Group|League", case=False).sum())
    md = [played // 18]

    def label(r, i):
        rnd = str(getattr(r, "round", ""))
        if "group" in rnd.lower() or "league" in rnd.lower():
            md[0] += 1
            return f"Matchday {md[0]}"
        return rnd or "Next games"

    sims = run.get("sims", 5000)
    out = dict(key="champions-league", name="Champions League", unit="MD", sims=sims,
               weeks=weeks(preds, label, lineups, facts), record=record(ledger), crowd=crowd(sim, "win"),
               crowd_text=dict(title="One dot, one ending in every thousand", verb="lift it",
                               note="The remaining league games use the model's own odds. The knockout bracket is seeded "
                                    "without the real draw, so read these as rough."))
    if cfg:
        b = cfg.get("backtest_metrics") or {}
        out["backtest"] = dict(n=b.get("n"), accuracy=_num(b.get("accuracy")), log_loss=_num(b.get("log_loss")),
                               seasons=len(cfg.get("test_seasons") or []))
        rows = sorted([r for r in (bt.get("stage1") or []) if _num(r.get("log_loss")) is not None], key=lambda r: r["log_loss"])
        out["specs"] = dict(
            games=specs.match_model(cfg, run.get("trained_on"), "Champions League, Europa League, Conference League "
                                    "and Super Cup games", rows, cfg.get("elo")),
            outlook=specs.ucl_outlook(sims), record=specs.record("Champions League"), lineups=specs.lineups())
    return out


def league(comp: str, lineups: dict, facts: dict) -> dict | None:
    info = LEAGUES[comp]
    d = STATE_DIR / "leagues" / comp
    if not d.exists():
        return None
    preds = _csv(d / "predictions.csv")
    sim = _csv(d / "table_simulation.csv")
    ledger = _csv(d / "ledger.csv")
    cfg = _json(d / "model_config.json")
    run = _json(d / "run.json")
    tab = _csv(d / "table.csv")
    played_rounds = int(round(tab.played.median())) if len(tab) else 0
    sims = run.get("sims", 5000)
    out = dict(key=info["key"], name=info["name"], unit="MW", sims=sims,
               weeks=weeks(preds, lambda r, i: f"Matchweek {played_rounds + i + 1}", lineups, facts),
               record=record(ledger), crowd=crowd(sim, "title"),
               crowd_text=dict(title="One dot, one champion in every thousand", verb="win the league",
                               note=f"All {run.get('remaining', 'the')} fixtures left are played out, goals drawn around the "
                                    "model's expected goals, and the table ranked on points, goal difference, goals."))
    if len(sim):
        t = sim.sort_values(["exp_points", "points"], ascending=False)
        out["table"] = dict(europe=info["europe"], relegated=info["relegated"], rows=[dict(
            club=r.club, played=int(r.played), points=int(r.points), gd=int(r.gd), exp_points=_num(r.exp_points, 1),
            title=_num(r.title), europe=_num(r.europe), relegated=_num(r.relegated)) for r in t.itertuples()])
    if cfg:
        b = cfg.get("backtest_metrics") or {}
        out["backtest"] = dict(n=b.get("n"), accuracy=_num(b.get("accuracy")), log_loss=_num(b.get("log_loss")),
                               seasons=len(cfg.get("test_seasons") or []))
        out["specs"] = dict(
            games=specs.match_model(cfg, run.get("trained_on"), f"{info['name']} games only (the ratings use every "
                                    "competition)", cfg.get("backtest"), _json(STATE_DIR / "model_config.json").get("elo")),
            outlook=specs.league_outlook(sims, info), record=specs.record(info["name"]), lineups=specs.lineups())
    return out


NBA_GAME_URL = "https://www.espn.com/nba/game/_/gameId/{}"


def nba_comp() -> dict | None:
    d = STATE_DIR / "nba"
    if not (d / "simulation.csv").exists():
        return None
    preds, sim, ledger = _csv(d / "predictions.csv"), _csv(d / "simulation.csv"), _csv(d / "ledger.csv")
    cfg, run, sheets = _json(d / "model_config.json"), _json(d / "run.json"), _json(d / "sheets.json")
    short = dict(zip(sim.team_id, sim.short)) if len(sim) else {}
    weeks_ = []
    if len(preds):
        preds["when"] = pd.to_datetime(preds.date, utc=True)
        preds["us_day"] = (preds.when - pd.Timedelta(hours=6)).dt.date.astype(str)  # US evening games: the US date
        for i, (day, g) in enumerate(sorted(preds.groupby("us_day"), key=lambda x: x[0])[:2]):
            rows = []
            for r in g.sort_values("when").itertuples():
                gs = (sheets.get("games") or {}).get(str(r.event_id), {})
                pre = gs.get("pre") or {}
                def info(side, tid):
                    t = dict(gs.get(side) or {}, ha=side)
                    pt = (pre.get("teams") or {}).get(str(tid), {})
                    if pt.get("injuries") is not None:
                        t["injuries"] = pt["injuries"]
                    if pt.get("leaders"):
                        t["leaders"] = pt["leaders"]
                    if side == "home" and pre.get("venue"):
                        t["venue"] = pre["venue"]
                    return t
                m = float(r.exp_margin)
                fav = r.home if m >= 0 else r.away
                rows.append(dict(date=day, kickoff=r.when.isoformat().replace("+00:00", "Z"), home=r.home, away=r.away,
                                 h=round(r.p_home, 3), d=None, a=round(1 - r.p_home, 3), margin=round(m, 1),
                                 score=f"{short.get(r.home_id if m >= 0 else r.away_id, fav)} by {abs(m):.0f}",
                                 live=bool(getattr(r, "live", False)), url=NBA_GAME_URL.format(int(r.event_id)),
                                 hi=info("home", r.home_id), ai=info("away", r.away_id)))
            label = pd.Timestamp(day).strftime("%A %-d %B")
            weeks_.append(dict(label=label, games=rows))
    rec = None
    s = ledger[ledger.status == "scored"].copy() if len(ledger) else pd.DataFrame()
    if len(s):
        s["date"] = pd.to_datetime(s.date, utc=True)
        s = s[s.season == s.season.max()].sort_values("date")
        s["p_actual"] = np.where(s.home_win == 1, s.p_home, 1 - s.p_home)
        live = s[~s.model.astype(str).str.contains("backfilled")]
        rec = dict(n=int(len(s)), right=int(s.correct.sum()), live=int(len(live)), log_loss=_num(s.log_loss.mean()),
                   elo_log_loss=_num(s.elo_log_loss.mean()),
                   games=[dict(d=str((r.date - pd.Timedelta(hours=6)).date()), ok=bool(r.correct), p=round(r.p_actual, 2),
                               t=f"{r.away} {int(r.away_score)} @ {r.home} {int(r.home_score)}") for r in s.itertuples()],
                   misses=[dict(d=str((r.date - pd.Timedelta(hours=6)).date()), home=r.home, away=r.away,
                                score=f"{int(r.home_score)}–{int(r.away_score)}", p=round(r.p_actual, 3))
                           for r in s.nsmallest(4, "p_actual").itertuples()])
    sims = run.get("sims", 5000)
    out = dict(key="nba", name="NBA", unit="WK", sport="nba", sims=sims, weeks=weeks_, record=rec,
               crowd_text=dict(title="One dot, one champion in every thousand", verb="win the title",
                               note=f"The {run.get('remaining', '')} regular-season games left are played with the model's "
                                    "odds, then the play-in and four best-of-seven rounds with Elo and home court."))
    if len(sim):
        top = sim.sort_values("title", ascending=False)
        k = 8
        out["crowd"] = dict(clubs=[dict(club=r.short, win=round(r.title, 4), elo=int(r.elo), pts=None)
                                   for r in top.head(k).itertuples()],
                            rest=round(float(top.iloc[k:].title.sum()), 4), rest_n=int(len(top) - k))
        out["nba_table"] = {c: [dict(team=r.team, short=r.short, w=int(r.wins), l=int(r.losses), exp=_num(r.exp_wins, 1),
                                     top6=_num(r.top6), playoffs=_num(r.playoffs), title=_num(r.title))
                                for r in sim[sim.conference == c].sort_values("exp_wins", ascending=False).itertuples()]
                            for c in ("East", "West")}
    if cfg:
        b = cfg.get("backtest_metrics") or {}
        out["backtest"] = dict(n=b.get("n"), accuracy=_num(b.get("accuracy")), log_loss=_num(b.get("log_loss")),
                               seasons=len(cfg.get("test_seasons") or []))
        out["specs"] = dict(games=specs.nba_model(cfg, run.get("trained_on")), outlook=specs.nba_outlook(sims),
                            record=specs.record("NBA"))
    return out


def bets_data() -> dict | None:
    """Everything the Bets tab draws; also written to site/bets.json so an open page can pick up new bets."""
    d = STATE_DIR / "bets"
    summary, b, log = _json(d / "summary.json"), _csv(d / "bets.csv"), _csv(d / "model_log.csv")
    if not summary:
        return None
    from bets.__main__ import ledgers
    out = dict(updated=summary.get("updated"), market=summary.get("market"), leagues={})
    if len(b):
        b = b.sort_values("when").reset_index(drop=True)
        b["day"] = (pd.to_datetime(b.when, utc=True) - pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
    for key, info in (summary.get("leagues") or {}).items():
        s_ = b[b.league == key] if len(b) else b
        lg = dict(name=info["name"], finished=info.get("finished", 0), no_price=info.get("no_price", 0), bets=[], changes=[])
        for r in s_.itertuples():
            lg["bets"].append(dict(t=r.when, d=r.day, g=f"{r.home} {r.score} {r.away}", k=r.pick_name, o=_num(r.ml, 0),
                                   w=int(bool(r.won)), p=_num(r.profit, 2), vb=int(bool(r.v_bet)), vk=r.v_name,
                                   vo=_num(r.v_ml, 0), v=_num(r.v_profit, 2), r=int(bool(r.backfilled)),
                                   m=str(getattr(r, "model", "") or "")))
        live = s_[~s_.backfilled.astype(bool)] if len(s_) else s_
        lg["live_from"] = str(live.when.iloc[0]) if len(live) else None
        if len(log):
            for r in log[log.league == key].itertuples():
                lg["changes"].append(dict(at=r.at, model=r.model, detail=r.detail if isinstance(r.detail, str) else ""))
        out["leagues"][key] = lg
    if len(b):
        cols = ["day", "league", "home", "away", "score", "pick_name", "ml", "won", "cashed", "profit", "p_pick"]
        out["recent"] = _safe(b.tail(30).iloc[::-1][cols].to_dict("records"))
        w = b[b.won]
        if len(w):
            out["longshots"] = _safe(w.sort_values("dec", ascending=False).head(5)[cols].to_dict("records"))
    try:
        g = ledgers()
        now = pd.Timestamp.now(tz="UTC")
        up = g[(g.status == "open") & (g.when > now)].sort_values("when").head(12)
        nxt = []
        for r in up.itertuples():
            pr = [r.p_home, r.p_draw if r.p_draw == r.p_draw else -1, r.p_away]
            i = max(range(3), key=lambda j: pr[j])
            nxt.append(dict(when=r.when.isoformat(), league=r.league, home=r.home, away=r.away,
                            pick=[r.home, "Draw", r.away][i], p=round(float(pr[i]), 3)))
        out["next"] = nxt
    except Exception as exc:
        print(f"  (next bets skipped: {exc})")
    return _safe(out)


def bets_comp() -> dict | None:
    """The fifth tab: $100 on every pick, settled at the closing price, one chart per competition."""
    data = bets_data()
    if not data:
        return None
    return dict(key="bets", name="Bets", kind="bets", data=data,
                specs=dict(bets=specs.bets(_json(STATE_DIR / "bets" / "summary.json"))))


def collect() -> dict:
    lineups = _json(STATE_DIR / "lineups.json")
    facts = _json(STATE_DIR / "facts.json")
    comps = [c for c in [ucl(lineups, facts)] + [league(c, lineups, facts) for c in LEAGUES] + [nba_comp(), bets_comp()] if c]
    out = {"updated": pd.Timestamp.now(tz="UTC").isoformat(), "repo": REPO, "comps": comps}
    tf = _csv(STATE_DIR / "transfers" / "value_forecast.csv")
    if len(tf):
        big = tf[tf.value >= 5e6]
        cols = ["name", "club", "age", "value", "pred_value", "p_move"]
        out["transfers"] = dict(
            risers=big.sort_values("pred_change", ascending=False).head(8)[cols].round(3).to_dict("records"),
            movers=tf[tf.value >= 1e7].sort_values("p_move", ascending=False).head(8)[cols].round(3).to_dict("records"),
            date=str(tf.snapshot.iloc[0])[:10] if "snapshot" in tf else None)
        try:
            out["transfers"]["spec"] = specs.transfers(_json(STATE_DIR / "transfers" / "metrics.json"))
        except Exception as exc:
            print(f"  (transfer spec skipped: {exc})")
    return out


PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


def _safe(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _safe(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_safe(v) for v in o]
    return o


def build() -> Path:
    SITE.mkdir(exist_ok=True)
    data = json.dumps(_safe(collect()), default=str).replace("</", "<\\/")
    (SITE / "index.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    bd = bets_data()
    if bd:  # an open page polls this for new bets
        (SITE / "bets.json").write_text(json.dumps(bd, default=str), encoding="utf-8")
    return SITE / "index.html"


if __name__ == "__main__":
    print(f"wrote {build()}")
