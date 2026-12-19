"""Paper bets: $100 on the model's pick for every game it predicted, in all four competitions.

Market: the match-result moneyline at DraftKings (home / draw / away for football, home / away for the NBA),
as ESPN publishes it. Each bet is settled at the closing price, the last price before kickoff, which ESPN
keeps on the game after it ends. The pick is the model's most likely outcome in its last prediction
before kickoff (the ledgers freeze a prediction once a game starts). Football moneylines are for the
90 minutes, so a knockout tie that goes to extra time settles as a draw.

Odds are never a model input. They are only used here, after the game, to price the bet.

Two ways of betting are tracked side by side:
  * every pick: $100 on the most likely outcome, every game.
  * value only: $100 on the outcome where the model's chance times the price is highest, only when that
    is above 1 (the model thinks the price is too long).

    python -m bets            # fetch missing closing prices, settle, write state/bets/
    python -m bets --no-fetch # settle with the prices already saved
"""
from __future__ import annotations

import argparse
import json
import math
import time

import pandas as pd

from ucl.config import STATE_DIR
from ucl.live import http_get

DIR = STATE_DIR / "bets"
ODDS = DIR / "odds.csv"
BETS = DIR / "bets.csv"
SUMMARY = DIR / "summary.json"
MODEL_LOG = DIR / "model_log.csv"
MODEL_LOG_COLS = ["league", "at", "model", "fingerprint", "detail"]
# What each competition's model was before this log existed (from the repository history)
SEED_LOG = [
    ("champions-league", "2026-12-17T20:32:30+00:00", "boosted_trees", "European games, 5 seasons, half-life 3"),
    ("champions-league", "2026-12-17T20:38:18+00:00", "ensemble", "European games, 10 seasons"),
    ("champions-league", "2026-12-17T21:20:54+00:00", "boosted_trees", "European games, 10 seasons"),
    ("champions-league", "2026-12-18T12:11:03+00:00", "poisson_goals", "Champions League games, 10 seasons"),
    ("premier-league", "2026-12-18T03:20:52+00:00", "dixon_coles", "8 seasons"),
    ("premier-league", "2026-12-18T13:24:18+00:00", "dixon_coles", "top-5 leagues pooled, 10 seasons, alpha 0.1"),
    ("la-liga", "2026-12-18T03:20:52+00:00", "ensemble", "8 seasons, half-life 3"),
    ("la-liga", "2026-12-18T12:11:03+00:00", "ensemble", "8 seasons"),
    ("la-liga", "2026-12-18T13:24:18+00:00", "ensemble", "top-5 leagues pooled, 10 seasons, alpha 0.3, max_depth 2, C 0.2"),
    ("nba", "2026-12-19T17:25:13+00:00", "ensemble", "7 seasons"),
]
CONFIGS = {"champions-league": STATE_DIR / "model_config.json",
           "premier-league": STATE_DIR / "leagues" / "GB1" / "model_config.json",
           "la-liga": STATE_DIR / "leagues" / "ES1" / "model_config.json",
           "nba": STATE_DIR / "nba" / "model_config.json"}


def _describe(c: dict) -> str:
    bits = []
    scope = c.get("scope")
    if scope:
        bits.append({"ucl": "Champions League games", "euro": "European games", "euro_q": "European games",
                     "top5": "top-5 leagues pooled", "league": "own league"}.get(scope, str(scope)))
    if c.get("lookback"):
        bits.append(f"{c['lookback']} seasons")
    if c.get("half_life"):
        bits.append(f"half-life {c['half_life']:g}")
    p = c.get("params")
    if isinstance(p, dict) and p:
        flat = []
        for k, v in p.items():
            flat += [f"{kk} {vv}" for kk, vv in v.items()] if isinstance(v, dict) else [f"{k} {v}"]
        bits.append(", ".join(flat))
    return ", ".join(bits)


def update_model_log() -> pd.DataFrame:
    """One row each time a competition's model (or its settings) changes; calibration refits don't count."""
    log = pd.read_csv(MODEL_LOG) if MODEL_LOG.exists() else pd.DataFrame(
        [dict(league=l, at=a, model=m, fingerprint="", detail=d) for l, a, m, d in SEED_LOG], columns=MODEL_LOG_COLS)
    now = pd.Timestamp.now(tz="UTC").isoformat()
    for key, path in CONFIGS.items():
        if not path.exists():
            continue
        c = json.loads(path.read_text())
        fp = json.dumps({k: c.get(k) for k in ("model", "scope", "lookback", "half_life", "params")}, sort_keys=True)
        mine = log[log.league == key]
        last = mine.iloc[-1] if len(mine) else None
        if last is not None and (last.fingerprint == fp or (not isinstance(last.fingerprint, str) or not last.fingerprint)
                                 and last.model == c.get("model") and last.detail == _describe(c)):
            if not isinstance(last.fingerprint, str) or not last.fingerprint:
                log.loc[mine.index[-1], "fingerprint"] = fp  # adopt the seed row
            continue
        log = pd.concat([log, pd.DataFrame([dict(league=key, at=now, model=c.get("model"), fingerprint=fp,
                                                 detail=_describe(c))])], ignore_index=True)
        print(f"  model change logged: {key} -> {c.get('model')} ({_describe(c)})")
    log.to_csv(MODEL_LOG, index=False)
    return log
STAKE = 100.0
ODDS_COLS = ["league", "event_id", "provider", "ml_home", "ml_draw", "ml_away", "after_90", "tries", "fetched_at"]
CORE = "https://sports.core.api.espn.com/v2/sports/{sport}/leagues/{slug}/events/{id}/competitions/{id}"

LEAGUES = [
    dict(key="champions-league", name="Champions League", sport="soccer", slug="uefa.champions",
         ledger=STATE_DIR / "ledger.csv"),
    dict(key="premier-league", name="Premier League", sport="soccer", slug="eng.1",
         ledger=STATE_DIR / "leagues" / "GB1" / "ledger.csv"),
    dict(key="la-liga", name="La Liga", sport="soccer", slug="esp.1",
         ledger=STATE_DIR / "leagues" / "ES1" / "ledger.csv"),
    dict(key="nba", name="NBA", sport="basketball", slug="nba", ledger=STATE_DIR / "nba" / "ledger.csv"),
]
LEAGUE_PHASE = ("group stage", "league", "laliga", "regular")


def american(v) -> float | None:
    """'+444', '-598', 'EVEN', 600.0 -> American odds as a number."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if (isinstance(v, float) and math.isnan(v)) or v == 0 else float(v)
    s = str(v).strip().upper()
    if s in ("EVEN", "EV", "PK"):
        return 100.0
    try:
        x = float(s.replace("+", ""))
        return x if x else None
    except ValueError:
        return None


def decimal(ml: float) -> float:
    return 1 + ml / 100 if ml > 0 else 1 + 100 / abs(ml)


def _ml(side: dict | None, close: dict | None = None):
    """Closing moneyline for one side, falling back to the headline moneyline (which is the close after kickoff)."""
    side = side or {}
    for v in ((((side.get("close") or {}).get("moneyLine")) or {}).get("american"), (close or {}).get("american"),
              side.get("moneyLine")):
        x = american(v)
        if x:
            return x
    return None


def parse_odds(d: dict) -> dict | None:
    """DraftKings first (ESPN's main book), else the first book that has moneylines."""
    items = d.get("items") or []
    items = sorted(items, key=lambda it: (0 if "draftkings" in str((it.get("provider") or {}).get("name", "")).lower().replace(" ", "") else 1))
    for it in items:
        h = _ml(it.get("homeTeamOdds"))
        a = _ml(it.get("awayTeamOdds"))
        if not (h and a):
            continue
        dr = None
        if it.get("drawOdds") is not None:
            dr = _ml(it.get("drawOdds"), ((it.get("close") or {}).get("draw")))
        name = str((it.get("provider") or {}).get("name", ""))
        name = "DraftKings" if "draftkings" in name.lower().replace(" ", "") else name
        return dict(provider=name, ml_home=h, ml_draw=dr, ml_away=a)
    return None


def _after_90(lg: dict, eid: int) -> bool | None:
    """Knockout football: did it go past 90 minutes? (The moneyline settles on the 90-minute score.)"""
    st = http_get(CORE.format(sport=lg["sport"], slug=lg["slug"], id=eid) + "/status")
    name = str(((st.get("type") or {}).get("name")) or "")
    if not name:
        return None
    return name.endswith(("_AET", "_PEN")) or "EXTRA" in name or "SHOOTOUT" in name


def ledgers() -> pd.DataFrame:
    """Every prediction in the four ledgers, in one shape."""
    out = []
    for lg in LEAGUES:
        if not lg["ledger"].exists():
            continue
        l = pd.read_csv(lg["ledger"])
        if not len(l):
            continue
        if lg["key"] == "nba":
            df = pd.DataFrame(dict(event_id=l.event_id.astype("int64"), when=pd.to_datetime(l.date, utc=True),
                                   home=l.home, away=l.away, p_home=l.p_home, p_draw=float("nan"), p_away=1 - l.p_home,
                                   status=l.status, round="regular",
                                   score=[f"{int(a)}-{int(b)}" if a == a and b == b else "" for a, b in zip(l.home_score, l.away_score)],
                                   result=[(0 if w == 1 else 2) if w == w else float("nan") for w in l.home_win],
                                   backfilled=l.model.astype(str).str.contains("backfill"),
                                   model=l.model.astype(str).str.replace(" (backfilled)", "", regex=False)))
        else:
            when = pd.to_datetime(l.kickoff if "kickoff" in l else l.date, utc=True, errors="coerce")
            when = when.fillna(pd.to_datetime(l.date, utc=True) + pd.Timedelta(hours=18))
            df = pd.DataFrame(dict(event_id=(-l.game_id).astype("int64"), when=when, home=l.home, away=l.away,
                                   p_home=l.p_home, p_draw=l.p_draw, p_away=l.p_away, status=l.status,
                                   round=l["round"].astype(str),
                                   score=[f"{int(a)}-{int(b)}" if a == a and b == b else "" for a, b in zip(l.home_goals, l.away_goals)],
                                   result=l.result, backfilled=l.model.astype(str).str.contains("backfill"),
                                   model=l.model.astype(str).str.replace(" (backfilled)", "", regex=False)))
            df = df[l.game_id.lt(0).values]  # ESPN games only (their ids carry the odds)
        out.append(df.assign(league=lg["key"]))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def fetch(games: pd.DataFrame, odds: pd.DataFrame, max_requests: int = 400) -> pd.DataFrame:
    """Closing prices for finished games that don't have one yet. Missing lines are retried for a few days."""
    now = pd.Timestamp.now(tz="UTC")
    have = {(r.league, int(r.event_id)): r for r in odds.itertuples()} if len(odds) else {}
    done = games[games.status == "scored"]
    todo = []
    for g in done.itertuples():
        r = have.get((g.league, int(g.event_id)))
        if r is not None and (r.ml_home == r.ml_home or r.tries >= 4 or now - g.when > pd.Timedelta(days=10) and r.tries >= 2):
            continue
        todo.append(g)
    print(f"  closing prices to fetch: {len(todo)} (capped at {max_requests})")
    rows, n, fails = [], 0, 0
    by_key = {lg["key"]: lg for lg in LEAGUES}
    for g in sorted(todo, key=lambda g: g.when, reverse=True):
        if n >= max_requests:
            break
        lg = by_key[g.league]
        try:
            d = http_get(CORE.format(sport=lg["sport"], slug=lg["slug"], id=int(g.event_id)) + "/odds"); n += 1
            o = parse_odds(d) or {}
            a90 = None
            if lg["sport"] == "soccer" and not str(g.round).lower().startswith(LEAGUE_PHASE) and o:
                a90 = _after_90(lg, int(g.event_id)); n += 1
        except Exception as exc:  # a flaky request never blocks the run; a run of them means ESPN wants a break
            print(f"    {g.league} {g.event_id}: {exc}")
            fails += 1
            if fails >= 5:
                print("  too many failed requests in a row: the rest wait for the next run")
                break
            continue
        fails = 0
        prev = have.get((g.league, int(g.event_id)))
        rows.append(dict(league=g.league, event_id=int(g.event_id), provider=o.get("provider", ""),
                         ml_home=o.get("ml_home"), ml_draw=o.get("ml_draw"), ml_away=o.get("ml_away"), after_90=a90,
                         tries=(0 if prev is None else int(prev.tries)) + 1, fetched_at=now.isoformat()))
        time.sleep(0.25)
    if rows:
        new = pd.DataFrame(rows, columns=ODDS_COLS)
        keep = odds[~odds.set_index(["league", "event_id"]).index.isin(new.set_index(["league", "event_id"]).index)] if len(odds) else odds
        odds = pd.concat([keep, new], ignore_index=True)
    print(f"  fetched {len(rows)} ({sum(r['ml_home'] is not None for r in rows)} with a price)")
    return odds


def settle(games: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """One row per finished game with a closing price: the $100 'every pick' bet and the 'value only' bet."""
    if not len(games) or not len(odds):
        return pd.DataFrame()
    o = odds.dropna(subset=["ml_home", "ml_away"])
    m = games[games.status == "scored"].merge(o, on=["league", "event_id"], how="inner")
    rows = []
    for g in m.itertuples():
        soccer = g.league != "nba"
        if soccer and not (g.ml_draw == g.ml_draw):
            continue
        probs = [g.p_home, g.p_draw if soccer else 0.0, g.p_away]
        mls = [g.ml_home, g.ml_draw if soccer else None, g.ml_away]
        decs = [decimal(x) if x else 0.0 for x in mls]
        res = int(g.result)
        if soccer and str(g.after_90) == "True":  # went to extra time: the 90-minute result was a draw
            res = 1
        pick = max(range(3), key=lambda i: probs[i])
        evs = [probs[i] * decs[i] - 1 if decs[i] else -1 for i in range(3)]
        vpick = max(range(3), key=lambda i: evs[i])
        names = [g.home, "Draw", g.away]
        won = pick == res
        rows.append(dict(
            league=g.league, event_id=g.event_id, when=g.when.isoformat(), home=g.home, away=g.away, score=g.score,
            backfilled=bool(g.backfilled), pick=["home", "draw", "away"][pick], pick_name=names[pick],
            p_pick=round(probs[pick], 4), ml=mls[pick], dec=round(decs[pick], 4), won=won, stake=STAKE,
            cashed=round(STAKE * decs[pick], 2) if won else 0.0,
            profit=round(STAKE * (decs[pick] - 1), 2) if won else -STAKE,
            implied=round(1 / decs[pick], 4),
            v_bet=evs[vpick] > 0, v_pick=["home", "draw", "away"][vpick], v_name=names[vpick], v_ml=mls[vpick],
            v_edge=round(evs[vpick], 4), v_won=vpick == res,
            v_cashed=round(STAKE * decs[vpick], 2) if (evs[vpick] > 0 and vpick == res) else 0.0,
            v_profit=(round(STAKE * (decs[vpick] - 1), 2) if vpick == res else -STAKE) if evs[vpick] > 0 else 0.0,
            provider=g.provider, model=getattr(g, "model", "")))
    return pd.DataFrame(rows).sort_values("when").reset_index(drop=True) if rows else pd.DataFrame()


def summarize(bets: pd.DataFrame, games: pd.DataFrame, odds: pd.DataFrame) -> dict:
    def block(b: pd.DataFrame) -> dict:
        v = b[b.v_bet] if len(b) else b
        return dict(n=int(len(b)), won=int(b.won.sum()) if len(b) else 0, staked=float(b.stake.sum()) if len(b) else 0.0,
                    cashed=round(float(b.cashed.sum()), 2) if len(b) else 0.0,
                    profit=round(float(b.profit.sum()), 2) if len(b) else 0.0,
                    avg_dec=round(float(b.dec.mean()), 3) if len(b) else None,
                    value=dict(n=int(len(v)), won=int(v.v_won.sum()) if len(v) else 0, staked=STAKE * len(v),
                               cashed=round(float(v.v_cashed.sum()), 2) if len(v) else 0.0,
                               profit=round(float(v.v_profit.sum()), 2) if len(v) else 0.0))
    done = games[games.status == "scored"] if len(games) else games
    out = dict(stake=STAKE, market="DraftKings moneyline (match result), closing price, via ESPN",
               updated=pd.Timestamp.now(tz="UTC").isoformat(), total=block(bets), leagues={})
    for lg in LEAGUES:
        b = bets[bets.league == lg["key"]] if len(bets) else bets
        d = done[done.league == lg["key"]] if len(done) else done
        out["leagues"][lg["key"]] = dict(name=lg["name"], **block(b), finished=int(len(d)),
                                         no_price=int(len(d) - len(b)))  # finished, but not priced (yet)
    if len(bets):
        out["total"]["replayed"] = int(bets.backfilled.sum())
        out["total"]["first"] = str(bets.when.min())[:10]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--max-requests", type=int, default=400)
    args = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    odds = pd.read_csv(ODDS) if ODDS.exists() else pd.DataFrame(columns=ODDS_COLS)
    games = ledgers()
    print(f"Paper bets: {len(games)} predictions in the ledgers, {int((games.status == 'scored').sum()) if len(games) else 0} finished")
    if not args.no_fetch and len(games):
        odds = fetch(games, odds, args.max_requests)
        odds.to_csv(ODDS, index=False)
    update_model_log()
    bets = settle(games, odds)
    bets.to_csv(BETS, index=False)
    s = summarize(bets, games, odds)
    SUMMARY.write_text(json.dumps(s, indent=1))
    t = s["total"]
    print(f"  {t['n']} bets, ${t['staked']:,.0f} staked, ${t['cashed']:,.2f} cashed out, profit ${t['profit']:+,.2f}")
    for k, v in s["leagues"].items():
        print(f"    {v['name']:<17} {v['n']:>4} bets  won {v['won']:>4}  cashed ${v['cashed']:>10,.2f}  profit ${v['profit']:+10,.2f}"
              f"  | value only: {v['value']['n']} bets, profit ${v['value']['profit']:+,.2f}")


if __name__ == "__main__":
    main()
