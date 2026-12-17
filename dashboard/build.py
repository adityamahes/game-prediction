"""Build the dashboard (site/index.html) from what the learning loop saved in state/.

    python -m dashboard.build

One self-contained page, no server: the data is embedded in the HTML, and the
learning workflow rebuilds and republishes it to GitHub Pages after every run.

Design: a gray console with one warm lamp. Each match is drawn as a balance:
100 dots, one per percent, piled on a beam that tips toward the side the model
favours. The next game sits in front at full size; later games recede. The
season simulation is a crowd of 1,000 simulated seasons that sorts itself into
the clubs that win them as you scroll.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.data import ROOT
from ucl.config import STATE_DIR

SITE = ROOT / "site"
REPO = "https://github.com/adityamahes/uefa-champions-league"


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _groups(preds: pd.DataFrame, played_league_games: int) -> list[dict]:
    """Split upcoming games into match weeks (games within 3 days of each other)."""
    out, cur, start = [], [], None
    for r in preds.sort_values([c for c in ("date", "kickoff") if c in preds]).itertuples():
        d = pd.Timestamp(r.date)
        if start is None or (d - start).days > 3:
            if cur:
                out.append(cur)
            cur, start = [], d
        cur.append(r)
    if cur:
        out.append(cur)
    groups, md = [], played_league_games // 18
    for g in out:
        rnd = str(getattr(g[0], "round", ""))
        if "group" in rnd.lower() or "league" in rnd.lower():
            md += 1
            label = f"Matchday {md}"
        else:
            label = rnd
        groups.append(dict(label=label, games=[dict(
            date=str(r.date)[:10],
            kickoff=(str(r.kickoff).replace(" ", "T") + "Z") if isinstance(getattr(r, "kickoff", None), str) else None,
            home=r.home, away=r.away, h=round(r.p_home, 3), d=round(r.p_draw, 3), a=round(r.p_away, 3),
            score=getattr(r, "likely_score", ""),
            xg=[round(getattr(r, "xg_home", 0) or 0, 1), round(getattr(r, "xg_away", 0) or 0, 1)],
            live=bool(getattr(r, "live", False))) for r in g]))
    return groups


def collect() -> dict:
    preds = _csv(STATE_DIR / "predictions.csv")
    sim = _csv(STATE_DIR / "season_simulation.csv")
    ledger = _csv(STATE_DIR / "ledger.csv")
    tf = _csv(STATE_DIR / "transfers" / "value_forecast.csv")
    cfg_path = STATE_DIR / "model_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    out = {"updated": pd.Timestamp.now(tz="UTC").isoformat(), "repo": REPO}
    s = ledger[ledger.status == "scored"].copy() if len(ledger) else pd.DataFrame()
    played_league = 0
    if len(s):
        s["date"] = pd.to_datetime(s.date)
        last = s.date.max()
        season_start = pd.Timestamp(last.year if last.month >= 7 else last.year - 1, 7, 1)
        s = s[s.date >= season_start].sort_values(["date", "game_id"])
        s["p_actual"] = [row[["p_home", "p_draw", "p_away"]].values[int(row.result)] for _, row in s.iterrows()]
        live = s[~s.model.astype(str).str.contains("backfilled")] if "model" in s else s
        out["record"] = dict(
            n=int(len(s)), right=int(s.correct.sum()), live=int(len(live)),
            log_loss=round(float(s.log_loss.mean()), 3), elo_log_loss=round(float(s.elo_log_loss.mean()), 3) if "elo_log_loss" in s else None,
            games=[dict(d=str(r.date.date()), ok=bool(r.correct), p=round(r.p_actual, 2),
                        t=f"{r.home} {int(r.home_goals)}-{int(r.away_goals)} {r.away}") for r in s.itertuples()],
            misses=[dict(d=str(r.date.date()), home=r.home, away=r.away, score=f"{int(r.home_goals)}–{int(r.away_goals)}",
                         p=round(r.p_actual, 3)) for r in s.nsmallest(4, "p_actual").itertuples()])
        if "round" in s:
            played_league = int(s["round"].astype(str).str.contains("Group|League", case=False).sum())
    if len(preds):
        out["weeks"] = _groups(preds, played_league)
    if cfg.get("backtest_metrics"):
        b = cfg["backtest_metrics"]
        out["backtest"] = dict(n=b["n"], accuracy=round(b["accuracy"], 3), log_loss=round(b["log_loss"], 3))
    if len(sim):
        top = sim.sort_values("win", ascending=False)
        out["crowd"] = dict(
            clubs=[dict(club=r.club, win=round(r.win, 4), elo=int(getattr(r, "elo", 0) or 0)) for r in top.head(8).itertuples()],
            rest=round(float(top.iloc[8:].win.sum()), 4), rest_n=int(len(top) - 8))
    if len(tf):
        big = tf[tf.value >= 5e6]
        cols = ["name", "club", "age", "value", "pred_value", "p_move"]
        out["risers"] = big.sort_values("pred_change", ascending=False).head(8)[cols].round(3).to_dict("records")
        out["movers"] = tf[tf.value >= 1e7].sort_values("p_move", ascending=False).head(8)[cols].round(3).to_dict("records")
        out["transfer_date"] = str(tf.snapshot.iloc[0])[:10] if "snapshot" in tf else None
    return out


PAGE = (Path(__file__).parent / "page.html").read_text(encoding="utf-8")


def build() -> Path:
    SITE.mkdir(exist_ok=True)
    data = json.dumps(collect(), default=str).replace("</", "<\\/")
    (SITE / "index.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    return SITE / "index.html"


if __name__ == "__main__":
    print(f"wrote {build()}")
