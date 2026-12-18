"""Search for a more accurate match model for each competition, without fooling ourselves.

    python -m ucl.improve                 # Champions League, Premier League, La Liga
    python -m ucl.improve --only GB1 --synthetic

Nested walk-forward, so the reported accuracy is honest:
  1. choose on VALIDATION seasons: model family x training data (own competition, or pooled with
     the other big leagues) x history length, then recency weighting and the model's own settings
     (regularisation, tree depth, number of trees ...);
  2. score the choice on the later TEST seasons it never saw, next to the model in use now;
  3. switch only if the test log loss is lower. Calibration is refitted on the chosen model's
     out-of-sample predictions.

Results go to state/improve.json and, when a model wins, into that competition's config.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common.data import TOP5_LEAGUES
from ucl import leagues
from ucl import models as M
from ucl.backtest import SCOPES, sample_weights
from ucl.config import MODEL_CONFIG, OOF, STATE_DIR

FAMILIES = ["poisson_goals", "dixon_coles", "boosted_goals", "boosted_dixon_coles", "logistic", "boosted_trees",
            "ensemble"]
GRIDS = {
    "poisson_goals": [dict(alpha=a) for a in (0.1, 0.3, 1.0, 3.0)],
    "dixon_coles": [dict(alpha=a) for a in (0.1, 0.3, 1.0, 3.0)],
    "logistic": [dict(C=c) for c in (0.02, 0.05, 0.2, 1.0)],
    "boosted_goals": [dict(max_depth=d, n_estimators=n, learning_rate=lr, min_child_weight=m)
                      for d, (n, lr), m in itertools.product((2, 3), ((200, 0.03), (500, 0.015)), (20, 80))],
    "boosted_trees": [dict(max_depth=d, n_estimators=n, learning_rate=lr, min_child_weight=m)
                      for d, (n, lr), m in itertools.product((2, 3), ((250, 0.03), (600, 0.015)), (15, 60))],
    "ensemble": [dict(poisson=dict(alpha=a), booster=dict(max_depth=d), logistic=dict(C=c))
                 for a, d, c in itertools.product((0.3, 1.0), (2, 3), (0.05, 0.2))],
}
GRIDS["boosted_dixon_coles"] = GRIDS["boosted_goals"]
TARGETS = {
    "CL": dict(name="Champions League", scopes=["ucl", "euro", "euro_q", "euro_top5"], lookbacks=(5, 10),
               min_games=100),
    "GB1": dict(name="Premier League", scopes=["own", "top5"], lookbacks=(5, 10), min_games=300),
    "ES1": dict(name="La Liga", scopes=["own", "top5"], lookbacks=(5, 10), min_games=300),
}


def scope_comps(comp: str, scope: str) -> set[str]:
    if scope == "own":
        return {comp}
    if scope == "top5":
        return set(TOP5_LEAGUES)
    return SCOPES[scope]


def oof(feats: pd.DataFrame, comp: str, cfg: dict, seasons: list[int]):
    """Walk-forward predictions for ``comp`` in ``seasons`` (each season from a model trained before it)."""
    P, Y, ids, dates = [], [], [], []
    comps = scope_comps(comp, cfg["scope"])
    for s in seasons:
        test = feats[(feats.competition_id == comp) & (feats.season == s) & feats.result.notna()]
        rows = feats[feats.competition_id.isin(comps) & feats.result.notna() & (feats.season < s)
                     & (feats.season >= s - cfg["lookback"]) & (feats.date < test.date.min())]
        if len(rows) < 150:
            raise ValueError(f"too little training data before {s}")
        w = sample_weights(rows.date, pd.Timestamp(s, 7, 1), cfg.get("half_life"))
        model = M.make(cfg["model"], cfg["features"], cfg.get("stack"), cfg.get("params"))
        M.fit(model, rows, rows.result.astype(int), w, goals=(rows.home_club_goals, rows.away_club_goals))
        P.append(model.predict_proba(test)); Y.append(test.result.astype(int).values)
        ids.append(test.game_id.values); dates.append(test.date.values)
    return np.vstack(P), np.concatenate(Y), np.concatenate(ids), np.concatenate(dates)


def score(feats, comp, cfg, seasons) -> float:
    try:
        p, y, *_ = oof(feats, comp, cfg, seasons)
    except ValueError:
        return float("inf")
    return M.metrics(p, y)["log_loss"]


def seasons_for(feats, comp, min_games) -> tuple[list[int], list[int]]:
    lg = feats[(feats.competition_id == comp) & feats.result.notna()]
    cur = int(feats[feats.competition_id == comp].season.max())
    full = [int(s) for s, n in lg.groupby("season").size().items() if s < cur and n >= min_games]
    n_test = 5 if comp == "CL" else 3
    n_test = min(n_test, max(1, len(full) // 2))
    return full[-2 * n_test:-n_test], full[-n_test:]


def current_config(comp: str) -> tuple[dict, object]:
    if comp == "CL":
        cfg = json.loads(MODEL_CONFIG.read_text())
        return cfg, MODEL_CONFIG
    path = leagues.league_dir(comp) / "model_config.json"
    cfg = leagues.load_config(comp) or dict(leagues.DEFAULT)
    cfg.setdefault("scope", "own")
    return cfg, path


def search(feats: pd.DataFrame, comp: str, families=FAMILIES, quick=False, verbose=True) -> dict:
    t0 = time.time()
    info = TARGETS[comp]
    current, path = current_config(comp)
    features = current["features"]
    val, test = seasons_for(feats, comp, info["min_games"])
    if verbose:
        print(f"\n== {info['name']}: choose on {val}, test on {test}")
    base = dict(features=features, half_life=None, params=None, stack=None)

    # stage A: family x training data x history
    stage_a = []
    for fam, scope, lb in itertools.product(families, info["scopes"], info["lookbacks"]):
        cfg = dict(base, model=fam, scope=scope, lookback=lb)
        stage_a.append((score(feats, comp, cfg, val), cfg))
    stage_a.sort(key=lambda x: x[0])
    if verbose:
        for ll, c in stage_a[:6]:
            print(f"  A {ll:.4f}  {c['model']:<20} {c['scope']:<10} {c['lookback']} seasons")

    # stage B: recency and the model's own settings, for the three best distinct families
    seen, finalists = set(), []
    for ll, c in stage_a:
        if c["model"] not in seen:
            seen.add(c["model"]); finalists.append((ll, c))
        if len(finalists) == (2 if quick else 3):
            break
    stage_b = list(finalists)
    for _, c in finalists:
        grid = GRIDS.get(c["model"], [None])[: (2 if quick else None)]
        for hl, params in itertools.product((None, 2.0), grid):
            if hl is None and params is None:
                continue
            cfg = dict(c, half_life=hl, params=params)
            stage_b.append((score(feats, comp, cfg, val), cfg))
    stage_b.sort(key=lambda x: x[0])
    best_val, best = stage_b[0]
    if verbose:
        for ll, c in stage_b[:5]:
            print(f"  B {ll:.4f}  {c['model']:<20} {c['scope']:<10} {c['lookback']}y hl={c['half_life']} {c['params']}")

    # the honest part: seasons the search never looked at
    p_new, y, ids, dates = oof(feats, comp, best, test)
    m_new = M.metrics(p_new, y)
    cur_cfg = dict(current, scope=current.get("scope", "own"))
    p_cur, _, _, _ = oof(feats, comp, cur_cfg, test)
    m_cur = M.metrics(p_cur, y)
    adopt = m_new["log_loss"] < m_cur["log_loss"] - 0.0005
    out = dict(name=info["name"], validation=val, test=test, chosen=best, val_log_loss=round(best_val, 5),
               test_new={k: round(v, 5) for k, v in m_new.items()}, test_current={k: round(v, 5) for k, v in m_cur.items()},
               current=dict(model=current["model"], scope=cur_cfg["scope"], lookback=current["lookback"],
                            half_life=current.get("half_life"), params=current.get("params")),
               adopted=bool(adopt), minutes=round((time.time() - t0) / 60, 1),
               top=[dict(log_loss=round(ll, 5), model=c["model"], scope=c["scope"], lookback=c["lookback"],
                         half_life=c["half_life"], params=c["params"]) for ll, c in stage_b[:10]])
    if verbose:
        print(f"  test {test}: chosen {m_new['log_loss']:.4f} / {m_new['accuracy']:.1%}   "
              f"current {m_cur['log_loss']:.4f} / {m_cur['accuracy']:.1%}   -> {'ADOPT' if adopt else 'keep current'}")
    if adopt:
        new = dict(current, **{k: best[k] for k in ("model", "scope", "lookback", "half_life", "params")})
        new.pop("stack", None)
        p_val, y_val, *_ = oof(feats, comp, best, val)
        new["calibration"] = M.fit_calibration(np.vstack([p_val, p_new]), np.concatenate([y_val, y]))
        new["backtest_metrics"] = {k: float(v) for k, v in m_new.items()}
        new["test_seasons"] = test
        new["improved_at"] = datetime.now(timezone.utc).isoformat(timespec="minutes")
        if comp == "CL":
            new["scope"] = best["scope"]
            pd.DataFrame(dict(game_id=ids, date=pd.to_datetime(dates).date, raw_home=p_new[:, 0], raw_draw=p_new[:, 1],
                              raw_away=p_new[:, 2], result=y)).to_csv(OOF, index=False)
        else:
            new["backtest"] = [dict(model=r["model"], lookback=r["lookback"], half_life=r["half_life"],
                                    log_loss=r["log_loss"], accuracy=None) for r in out["top"]]
        path.write_text(json.dumps(new, indent=1, default=float))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(TARGETS))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smaller search (for tests)")
    args = ap.parse_args(argv)
    from ucl.games import load_all_games
    from ucl.learn import load_config as ucl_config

    synthetic = True if args.synthetic else None
    games, _ = load_all_games(synthetic, refresh=False)
    if synthetic:
        games = leagues.hide_recent_results(games)
    feats, _ = leagues.league_features(games, ucl_config()["elo"], synthetic)
    fams = ["poisson_goals", "logistic", "boosted_goals"] if args.quick else FAMILIES
    report = {}
    for comp in args.only or list(TARGETS):
        if comp == "CL" and not MODEL_CONFIG.exists():
            continue
        try:
            report[comp] = search(feats, comp, fams, quick=args.quick)
        except Exception as exc:
            print(f"  ({TARGETS[comp]['name']} skipped: {exc!r})")
    p = STATE_DIR / "improve.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(report)
    p.write_text(json.dumps(old, indent=1, default=float))


if __name__ == "__main__":
    main()
