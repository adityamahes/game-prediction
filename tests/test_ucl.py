"""Tests for the Champions League system, offline: the live feed is simulated by
replaying synthetic games as ESPN-style JSON with different team ids and names."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from common import data
from common.synthetic import make_dataset


@pytest.fixture()
def state(tmp_path, monkeypatch):
    """Point all state files at a temp dir."""
    monkeypatch.setenv("UCL_STATE_DIR", str(tmp_path))
    import ucl.config, ucl.live, ucl.teams, ucl.games, ucl.backtest, ucl.learn
    for m in (ucl.config, ucl.live, ucl.teams, ucl.games, ucl.backtest, ucl.learn):
        importlib.reload(m)
    return tmp_path


def espn_event(row, names, state="post"):
    """A synthetic game in ESPN's JSON shape. ESPN ids = club id + 7000; names lose 'Football Club'."""
    def comp(cid, side, goals):
        return {"homeAway": side, "score": None if state == "pre" else str(int(goals)),
                "team": {"id": str(cid + 7000), "displayName": names[cid].replace(" Football Club", "").upper()}}
    return {"id": str(900000 + int(row.game_id)), "date": f"{row.date:%Y-%m-%d}T19:00Z",
            "season": {"slug": "league-phase" if "Group" in str(row.round) else "round-of-16"},
            "status": {"type": {"state": state, "completed": state == "post"}},
            "competitions": [{"neutralSite": False, "competitors": [comp(row.home_club_id, "home", row.home_club_goals),
                                                                     comp(row.away_club_id, "away", row.away_club_goals)]}]}


def fake_getter(games, names, cutoff):
    """Serve synthetic games as ESPN month responses; games after ``cutoff`` show as not yet played."""
    slugs = {"GB1": "eng.1", "ES1": "esp.1", "IT1": "ita.1", "CL": "uefa.champions"}

    def get(url):
        slug = url.split("/soccer/")[1].split("/")[0]
        comp = {v: k for k, v in slugs.items()}.get(slug)
        if comp is None:
            return {"error": 400}
        ym = url.split("dates=")[1][:6]
        g = games[(games.competition_id == comp) & (games.date.dt.strftime("%Y%m") == ym)]
        events = [espn_event(r, names, "post" if (r.date < cutoff and r.home_club_goals == r.home_club_goals) else "pre")
                  for r in g.itertuples()]
        return {"events": events[:99]}
    return get


def test_team_names_normalise():
    from ucl.teams import norm_name, similarity

    assert norm_name("FC Bayern München") == norm_name("Bayern Munich")
    assert similarity("Internazionale", "Inter Milan") >= 0.88
    assert similarity("Atlético de Madrid", "Atletico Madrid") == 1.0
    assert similarity("Arsenal", "Chelsea") < 0.5


def test_live_feed_mapping_and_merge(state, monkeypatch):
    from datetime import datetime, timezone

    from ucl import games as G
    from ucl import live

    full = make_dataset()["games"]
    names = dict(zip(make_dataset()["clubs"].club_id, make_dataset()["clubs"].name))
    cutoff = pd.Timestamp("2025-10-15")
    # Transfermarkt copy stops at the cutoff; the "live feed" covers the last few months
    tm_full = G.tm_games(True)
    tm = tm_full[tm_full.date < cutoff]
    monkeypatch.setattr(G, "tm_games", lambda synthetic=None: tm)
    monkeypatch.setattr(live, "LIVE_START", "2025-08")
    getter = fake_getter(full, names, pd.Timestamp("2025-11-20"))
    games, tmap = G.load_all_games(True, refresh=True, getter=getter, now=datetime(2025, 11, 20, tzinfo=timezone.utc),
                                   verbose=False)
    # every ESPN team was matched to the right club through the overlapping results
    assert len(tmap) == 60 and (tmap.method == "results").all()
    assert (tmap.club_id == tmap.espn_id - 7000).all()
    # no game counted twice, nothing lost
    played = games[games.status == "post"]
    key = played[["home_club_id", "away_club_id", "date"]].astype(str).agg("|".join, axis=1)
    assert not key.duplicated().any()
    expected = tm_full[(tm_full.date < pd.Timestamp("2025-11-20")) & (tm_full.status == "post")
                       & tm_full.competition_id.isin(["GB1", "ES1", "IT1", "CL"])]
    assert len(played) == len(expected)
    assert (games.source == "espn").any() and (games[games.source == "espn"].status == "pre").any()


def test_features_have_no_lookahead():
    from ucl import features as F
    from ucl.games import tm_games

    g = tm_games(True)
    f1, _ = F.build(g, synthetic=True)
    gid = f1[(f1.competition_id == "CL") & f1.result.notna()].game_id.iloc[200]
    g2 = g.copy()
    g2.loc[g2.game_id == gid, ["home_club_goals", "away_club_goals"]] = [9, 0]
    f2, _ = F.build(g2, synthetic=True)
    a = f1.set_index("game_id").loc[gid, F.FEATURES].astype(float).fillna(0)
    b = f2.set_index("game_id").loc[gid, F.FEATURES].astype(float).fillna(0)
    assert np.allclose(a, b)
    ko = f1[(f1.is_second_leg == 1)]
    assert len(ko) and (f1[f1["round"].astype(str).str.contains("1st")].is_second_leg == 0).all()


def test_backtest_then_learning_loop(state):
    from ucl import backtest, learn
    from ucl.config import LEDGER, MODEL_CONFIG, REPORT

    cfg, table = backtest.main(["--synthetic", "--folds", "3", "--quick"])
    assert MODEL_CONFIG.exists() and len(table) > 5
    elo_only = table[table.model == "elo_only"].log_loss.min()
    assert table.log_loss.min() <= elo_only
    out = learn.main(["--synthetic", "--sims", "200"])
    preds = out["preds"]
    # backfill: this season's finished games were replayed as if live and scored immediately
    backfilled = out["ledger"][out["ledger"].model.astype(str).str.contains("backfilled")]
    assert len(backfilled) == 64 and (backfilled.status == "scored").all()
    assert (pd.to_datetime(backfilled.predicted_at) < pd.to_datetime(backfilled.date)).all()
    assert len(preds) > 10
    assert np.allclose(preds[["p_home", "p_draw", "p_away"]].sum(axis=1), 1)
    assert REPORT.exists() and "Upcoming games" in REPORT.read_text()

    # pretend the games were played: the next run scores them and learns calibration from them
    led = pd.read_csv(LEDGER)
    assert (led.status == "open").sum() == len(preds) and (led.status == "scored").sum() == 64
    import ucl.features as F
    real_build = F.build

    def played_build(games, params=None, synthetic=None, feature_comps=None):
        f, r = real_build(games, params, synthetic, feature_comps)
        m = f.game_id.isin(preds.game_id)
        rng = np.random.default_rng(1)
        f.loc[m, "home_club_goals"] = rng.poisson(1.5, m.sum())
        f.loc[m, "away_club_goals"] = rng.poisson(1.2, m.sum())
        f.loc[m, "result"] = np.where(f.loc[m, "home_club_goals"] > f.loc[m, "away_club_goals"], 0,
                                      np.where(f.loc[m, "home_club_goals"] == f.loc[m, "away_club_goals"], 1, 2))
        return f, r

    learn.F.build = played_build
    try:
        out2 = learn.main(["--synthetic", "--sims", "200"])
    finally:
        learn.F.build = real_build
    led = out2["ledger"]
    assert (led.status == "scored").sum() == len(preds) + 64
    assert led.log_loss.notna().sum() == len(preds) + 64
    assert out2["calibration"]["source"].startswith(f"{len(preds) + 64} live")
    assert "games scored" in REPORT.read_text()


def test_season_simulation_36_teams():
    from ucl.simulate import EloGoals, simulate_season

    rng = np.random.default_rng(0)
    teams = list(range(1, 37))
    ratings = {t: 1500 + 10 * t for t in teams}
    rows, gid = [], 1
    for md in range(8):
        perm = rng.permutation(teams)
        for a, b in zip(perm[::2], perm[1::2]):
            played = md < 6
            d = (ratings[a] - ratings[b] + 60) / 400
            rows.append(dict(game_id=gid, competition_id="CL", season=2026, round="Group Stage",
                             home_club_id=a, away_club_id=b, neutral=0.0, elo_diff=ratings[a] - ratings[b],
                             home_club_goals=rng.poisson(1.4 * np.exp(0.6 * d)) if played else np.nan,
                             away_club_goals=rng.poisson(1.2 * np.exp(-0.6 * d)) if played else np.nan))
            gid += 1
    f = pd.DataFrame(rows)
    f["result"] = np.where(f.home_club_goals > f.away_club_goals, 0, np.where(f.home_club_goals == f.away_club_goals, 1, 2))
    f.loc[f.home_club_goals.isna(), "result"] = np.nan
    hist = pd.concat([f[f.result.notna()]] * 20)  # more history so the goals model is well determined
    eg = EloGoals().fit(hist)
    sim = simulate_season(f, 2026, pd.DataFrame(), ratings, eg, {t: f"T{t}" for t in teams}, n=500)
    assert len(sim) == 36
    assert np.isclose(sim.win.sum(), 1) and np.isclose(sim.reach_final.sum(), 2)
    assert np.isclose(sim.top8.sum(), 8) and np.allclose(sim.top8 + sim.playoff + sim.out, 1)
    strong, weak = sim[sim.club_id > 31].win.sum(), sim[sim.club_id <= 5].win.sum()
    assert strong > weak  # stronger teams win more often
