"""Build the dashboard (site/index.html) from what the learning loop saved in state/.

    python -m dashboard.build

One self-contained page, no server: the data is embedded in the HTML, and the
learning workflow rebuilds and republishes it to GitHub Pages after every run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.data import ROOT
from ucl.config import STATE_DIR

SITE = ROOT / "site"


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def collect() -> dict:
    preds = _csv(STATE_DIR / "predictions.csv")
    sim = _csv(STATE_DIR / "season_simulation.csv")
    ledger = _csv(STATE_DIR / "ledger.csv")
    elo = _csv(STATE_DIR / "elo_ratings.csv")
    tf = _csv(STATE_DIR / "transfers" / "value_forecast.csv")
    cfg = json.loads((STATE_DIR / "model_config.json").read_text()) if (STATE_DIR / "model_config.json").exists() else {}

    out = {"updated": pd.Timestamp.now(tz="UTC").strftime("%d %b %Y, %H:%M UTC")}
    if len(preds):
        p = preds.sort_values(["date", "kickoff"])
        out["upcoming"] = [dict(date=str(r.date)[:10], kickoff=str(r.kickoff)[:16] if isinstance(r.kickoff, str) else "",
                                home=r.home, away=r.away, h=round(r.p_home, 3), d=round(r.p_draw, 3),
                                a=round(r.p_away, 3), score=r.likely_score, xg=f"{r.xg_home:.1f}-{r.xg_away:.1f}")
                           for r in p.itertuples()]
    if len(sim):
        out["outlook"] = sim.head(16)[["club", "points", "played", "top8", "playoff", "out", "reach_qf", "reach_final",
                                       "win"]].round(3).to_dict("records")
    s = ledger[ledger.status == "scored"] if len(ledger) else ledger
    if len(s):
        s = s.sort_values("date")
        live = s[~s.model.astype(str).str.contains("backfilled")]
        out["record"] = dict(n=int(len(s)), live=int(len(live)), accuracy=round(float(s.correct.mean()), 3),
                             log_loss=round(float(s.log_loss.mean()), 3), elo_log_loss=round(float(s.elo_log_loss.mean()), 3),
                             cal=cfg.get("calibration"))
        out["results"] = [dict(date=str(r.date)[:10], home=r.home, away=r.away, score=f"{int(r.home_goals)}-{int(r.away_goals)}",
                               h=round(r.p_home, 3), d=round(r.p_draw, 3), a=round(r.p_away, 3), ok=bool(r.correct),
                               backfilled="backfilled" in str(r.model))
                          for r in s.tail(30).iloc[::-1].itertuples()]
    if cfg.get("backtest_metrics"):
        b = cfg["backtest_metrics"]
        out["backtest"] = dict(n=b["n"], accuracy=round(b["accuracy"], 3), log_loss=round(b["log_loss"], 3),
                               model=cfg.get("model"), seasons=cfg.get("test_seasons"))
    if len(elo):
        e = elo[elo.in_ucl].head(20) if "in_ucl" in elo else elo.head(20)
        out["elo"] = [dict(club=r.club, elo=int(round(r.elo))) for r in e.itertuples()]
    if len(tf):
        big = tf[tf.value >= 5e6]
        cols = ["name", "club", "age", "value", "pred_value", "p_move"]
        out["risers"] = big.sort_values("pred_change", ascending=False).head(10)[cols].round(3).to_dict("records")
        out["movers"] = tf[tf.value >= 1e7].sort_values("p_move", ascending=False).head(10)[cols].round(3).to_dict("records")
        out["transfer_date"] = str(tf.snapshot.iloc[0])[:10] if "snapshot" in tf else ""
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Champions League predictions</title>
<style>
:root{--bg:#0b1020;--card:#141b2f;--line:#24304d;--text:#e8ecf6;--muted:#93a0bd;--home:#3b82f6;--draw:#94a3b8;--away:#f59e0b;--ok:#22c55e;--bad:#ef4444;--accent:#a5b4fc}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text)}
main{max-width:860px;margin:0 auto;padding:20px 14px 60px}h1{font-size:22px;margin:0}h2{font-size:15px;text-transform:uppercase;letter-spacing:.06em;color:var(--accent);margin:30px 0 10px}
.sub{color:var(--muted);font-size:13px;margin-top:4px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin-bottom:10px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px}.stat .v{font-size:24px;font-weight:700}.stat .l{color:var(--muted);font-size:12px}
.match .teams{display:flex;justify-content:space-between;font-weight:600;gap:8px}.match .meta{color:var(--muted);font-size:12px;margin-top:6px;display:flex;justify-content:space-between}
.bar{display:flex;height:22px;border-radius:6px;overflow:hidden;margin-top:8px;font-size:12px;font-weight:600}.bar div{display:flex;align-items:center;justify-content:center;color:#0b1020;min-width:0;white-space:nowrap;overflow:hidden}
.bh{background:var(--home)}.bd{background:var(--draw)}.ba{background:var(--away)}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:7px 6px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:500;font-size:12px}
.day{color:var(--muted);font-size:13px;margin:16px 0 6px}.ok{color:var(--ok)}.bad{color:var(--bad)}.tag{font-size:11px;color:var(--muted);border:1px solid var(--line);border-radius:4px;padding:0 4px;margin-left:4px}
.pct{display:inline-block;min-width:44px}.w{position:relative}.w span{position:relative}.w i{position:absolute;left:0;top:3px;bottom:3px;background:#3b82f633;border-radius:3px}
.legend{display:flex;gap:14px;font-size:12px;color:var(--muted)}.legend b{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
footer{color:var(--muted);font-size:12px;margin-top:40px}a{color:var(--accent)}
</style></head><body><main>
<h1>⚽ Champions League predictions</h1><div class="sub" id="updated"></div>
<div id="app"></div>
<footer>A model that learns from every result: it predicts before kickoff, checks itself afterwards and retrains.
Learning project, not betting advice. <a href="https://github.com/adityamahes/uefa-champions-league">How it works</a></footer>
</main>
<script>
const D = __DATA__;
const pct = x => Math.round(x*100)+'%';
const eur = v => v>=1e6 ? '€'+(v/1e6).toFixed(1)+'m' : '€'+Math.round(v/1e3)+'k';
const fmtDay = s => new Date(s+'T12:00:00Z').toLocaleDateString(undefined,{weekday:'long',day:'numeric',month:'long'});
const esc = s => String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
document.getElementById('updated').textContent = 'Updated '+D.updated;
let h = '';
function bar(r){return `<div class="bar"><div class="bh" style="width:${r.h*100}%">${r.h>.12?pct(r.h):''}</div><div class="bd" style="width:${r.d*100}%">${r.d>.12?pct(r.d):''}</div><div class="ba" style="width:${r.a*100}%">${r.a>.12?pct(r.a):''}</div></div>`}
if (D.record){const r=D.record;
 h+=`<h2>How it's doing this season</h2><div class="stats">
 <div class="card stat"><div class="v">${pct(r.accuracy)}</div><div class="l">results called right (${r.n} games)</div></div>
 <div class="card stat"><div class="v">${r.log_loss}</div><div class="l">log loss (Elo-only ${r.elo_log_loss}; lower is better)</div></div>
 ${D.backtest?`<div class="card stat"><div class="v">${pct(D.backtest.accuracy)}</div><div class="l">past 5 seasons (${D.backtest.n} games)</div></div>`:''}</div>`;}
if (D.upcoming){h+=`<h2>Upcoming games</h2><div class="legend"><span><b class="bh"></b>Home win</span><span><b class="bd"></b>Draw</span><span><b class="ba"></b>Away win</span></div>`;
 let last='';for(const r of D.upcoming){if(r.date!==last){h+=`<div class="day">${fmtDay(r.date)}</div>`;last=r.date}
 h+=`<div class="card match"><div class="teams"><span>${esc(r.home)}</span><span>${esc(r.away)}</span></div>${bar(r)}<div class="meta"><span>Likely ${r.score}</span><span>xG ${r.xg}</span></div></div>`}}
if (D.outlook){h+=`<h2>Who wins it? (5,000 simulations)</h2><div class="card"><table><tr><th>Club</th><th>Pts</th><th>Top 8</th><th>Quarters</th><th>Final</th><th>Win</th></tr>`+
 D.outlook.map(r=>`<tr><td>${esc(r.club)}</td><td>${r.points}</td><td>${pct(r.top8)}</td><td>${pct(r.reach_qf)}</td><td>${pct(r.reach_final)}</td><td class="w"><i style="width:${Math.min(r.win*250,100)}%"></i><span><b>${pct(r.win)}</b></span></td></tr>`).join('')+`</table></div>`}
if (D.results){h+=`<h2>Latest results vs predictions</h2><div class="card"><table><tr><th>Game</th><th>Score</th><th>Predicted H/D/A</th><th></th></tr>`+
 D.results.map(r=>`<tr><td>${esc(r.home)} v ${esc(r.away)}${r.backfilled?'<span class="tag">replay</span>':''}</td><td>${r.score}</td><td>${pct(r.h)} / ${pct(r.d)} / ${pct(r.a)}</td><td class="${r.ok?'ok':'bad'}">${r.ok?'✓':'✗'}</td></tr>`).join('')+`</table>
 <div class="sub">"replay" = game played before the system started, predicted afterwards using only data from before kickoff.</div></div>`}
if (D.elo){h+=`<h2>Strongest teams (Elo rating)</h2><div class="card"><table><tr><th>Club</th><th>Elo</th></tr>`+D.elo.map(r=>`<tr><td>${esc(r.club)}</td><td>${r.elo}</td></tr>`).join('')+`</table></div>`}
if (D.risers){const t=(rows,title)=>`<h2>${title}</h2><div class="card"><table><tr><th>Player</th><th>Age</th><th>Now</th><th>In 12 months</th><th>Move chance</th></tr>`+
 rows.map(r=>`<tr><td>${esc(r.name)}<div class="sub">${esc(r.club)}</div></td><td>${Math.round(r.age)}</td><td>${eur(r.value)}</td><td>${eur(r.pred_value)}</td><td>${pct(r.p_move)}</td></tr>`).join('')+`</table><div class="sub">From Transfermarkt values as of ${D.transfer_date}.</div></div>`;
 h+=t(D.risers,'Transfer market: biggest predicted risers')+t(D.movers,'Most likely to move');}
document.getElementById('app').innerHTML=h;
</script></body></html>"""


def build() -> Path:
    SITE.mkdir(exist_ok=True)
    data = json.dumps(collect(), default=str).replace("</", "<\\/")
    (SITE / "index.html").write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    return SITE / "index.html"


if __name__ == "__main__":
    print(f"wrote {build()}")
