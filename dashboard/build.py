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

import pandas as pd

from common.data import ROOT
from dashboard import specs
from ucl.config import STATE_DIR
from ucl.leagues import LEAGUES
from ucl.lineups import rounds

SITE = ROOT / "site"
REPO = "https://github.com/adityamahes/uefa-champions-league"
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


def collect() -> dict:
    lineups = _json(STATE_DIR / "lineups.json")
    facts = _json(STATE_DIR / "facts.json")
    comps = [c for c in [ucl(lineups, facts)] + [league(c, lineups, facts) for c in LEAGUES] if c]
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
    return SITE / "index.html"


if __name__ == "__main__":
    print(f"wrote {build()}")
