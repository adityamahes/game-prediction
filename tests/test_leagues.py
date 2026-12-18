"""Premier League / La Liga models, the table simulation and the line-up parsing, offline."""
import importlib
import json

import pandas as pd
import pytest


@pytest.fixture()
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("UCL_STATE_DIR", str(tmp_path))
    import ucl.config, ucl.live, ucl.teams, ucl.games, ucl.backtest, ucl.learn, ucl.leagues, ucl.lineups
    for m in (ucl.config, ucl.live, ucl.teams, ucl.games, ucl.backtest, ucl.learn, ucl.leagues, ucl.lineups):
        importlib.reload(m)
    return tmp_path


def test_leagues_tune_predict_simulate(state):
    from ucl import leagues
    leagues.main(["--synthetic", "--tune", "--sims", "300"])
    for comp in leagues.LEAGUES:
        d = state / "leagues" / comp
        cfg = json.loads((d / "model_config.json").read_text())
        assert cfg["model"] in leagues.CANDIDATES and cfg["backtest_metrics"]["log_loss"] < 1.0986
        preds = pd.read_csv(d / "predictions.csv")
        assert len(preds) and (preds[["p_home", "p_draw", "p_away"]].sum(axis=1) - 1).abs().max() < 1e-6
        sim = pd.read_csv(d / "table_simulation.csv")
        assert abs(sim.title.sum() - 1) < 1e-6 and abs(sim.relegated.sum() - 3) < 1e-6
        assert (sim.exp_points >= sim.points).all()
        ledger = pd.read_csv(d / "ledger.csv")
        scored = ledger[ledger.status == "scored"]
        assert len(scored) and scored.model.str.contains("backfilled").all()  # replayed, never seeing their own result


def test_lineup_parsing():
    from ucl import lineups
    summary = {"rosters": [{"team": {"id": "86"}, "formation": "4-3-3", "roster": [
        {"starter": i < 11, "formationPlace": str(i + 1), "jersey": str(i + 1),
         "athlete": {"displayName": f"Player {i}", "lastName": f"P{i}"}, "position": {"abbreviation": "M"}}
        for i in range(18)]}]}
    xi = lineups.parse_summary(summary)
    assert xi["86"]["formation"] == "4-3-3" and len(xi["86"]["starters"]) == 11
    assert xi["86"]["starters"][0]["short"] == "P0"
    assert lineups.parse_summary({"rosters": []}) == {}
    roster = {"athletes": [{"position": "Forwards", "items": [{"displayName": "Kylian Mbappé"}]},
                           {"position": "Mid", "items": [{"displayName": "Jude Bellingham"}, {"displayName": "Nobody"}]}]}
    names = lineups.parse_roster(roster)
    assert names == ["Kylian Mbappé", "Jude Bellingham", "Nobody"]
    known = lineups.known(names, {"kylian mbappe": 2e8, "jude bellingham": 1.8e8})
    assert [k["name"] for k in known] == ["Kylian Mbappé", "Jude Bellingham"]
