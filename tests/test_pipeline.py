"""End-to-end tests on the synthetic dataset (no network or API keys needed).

    python -m pytest -q
"""
import sys
import types

import numpy as np
import pandas as pd
import pytest

from common import data
from common.synthetic import make_dataset


def test_synthetic_schema():
    d = make_dataset()
    assert {"game_id", "season", "home_club_goals", "away_club_goals"} <= set(d["games"].columns)
    assert {"player_id", "market_value_in_eur", "sub_position", "last_season"} <= set(d["players"].columns)
    assert {"game_id", "player_id", "minutes_played", "goals", "assists"} <= set(d["appearances"].columns)
    g = d["games"]
    home_win = (g.home_club_goals > g.away_club_goals).mean()
    assert 0.38 < home_win < 0.56  # realistic home advantage


def test_helpers():
    from scout.__main__ import parse_money

    assert parse_money("80m") == 80e6 and parse_money("€1.5b") == 1.5e9 and parse_money("500k") == 5e5
    assert data.short_name("Manchester United Football Club") == "Man Utd"
    assert data.short_name("Arsenal Football Club") == "Arsenal"
    clubs = pd.DataFrame(dict(club_id=[1, 2, 3], name=["Arsenal Football Club", "Manchester City Football Club",
                                                       "Manchester United Football Club"]))
    assert data.resolve_club("arsenal", clubs).club_id == 1
    assert data.resolve_club("man utd", clubs).club_id == 3
    with pytest.raises(ValueError):
        data.resolve_club("manchester", clubs)


def test_match_features_are_leak_free():
    from match_predictor.features import FEATURES, build_features

    df = build_features(synthetic=True)
    games = data.load("games", True)
    gid = df[df.season == df.season.max() - 1].game_id.iloc[50]
    changed = games.copy()
    changed.loc[changed.game_id == gid, ["home_club_goals", "away_club_goals"]] = [7, 0]
    df2 = build_features(changed, synthetic=True)
    a = df.set_index("game_id").loc[gid, FEATURES].astype(float)
    b = df2.set_index("game_id").loc[gid, FEATURES].astype(float)
    assert np.allclose(a.fillna(0), b.fillna(0))


def test_match_predictor_beats_baseline_and_predicts():
    from match_predictor import predict, train

    results, best = train.main(["--synthetic"])
    assert results[best]["test"]["log_loss"] < results["baseline_prior"]["test"]["log_loss"]
    games = data.load("games", True)
    names = sorted(games[(games.season == games.season.max()) & (games.competition_id == "GB1")].home_club_name.map(data.short_name).unique())
    out = predict.predict_fixtures([(names[0], names[1], None)], synthetic=True)
    probs = out[["home_win", "draw", "away_win"]].values
    assert probs.shape == (1, 3) and abs(probs.sum() - 1) < 1e-6


def test_cli_train_then_predict(tmp_path):
    """Run the scripts the way a user does, so saved models must load in a fresh process."""
    import subprocess

    from common.data import ROOT

    games = data.load("games", True)
    gb = games[(games.season == games.season.max()) & (games.competition_id == "GB1")]
    a, b = sorted(gb.home_club_name.map(data.short_name).unique())[:2]
    run = lambda *args: subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True,
                                       capture_output=True, text=True).stdout
    run("match_predictor.train", "--synthetic")
    out = run("match_predictor.predict", "--synthetic", "--home", a, "--away", b)
    assert a in out and "%" in out


def test_player_value_model():
    from player_value import analyze, train

    results, best = train.main(["--synthetic"])
    assert results[best]["r2_log"] > 0.5
    rows = analyze.score_players(synthetic=True)
    assert len(rows) > 50 and rows.model_value.gt(0).all()


def _fake_llm_modules(monkeypatch):
    calls = {}

    class _OpenAI:
        def __init__(self):
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

        def _create(self, **kw):
            calls["openai"] = kw
            msg = types.SimpleNamespace(content="# OpenAI report")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class _Anthropic:
        def __init__(self):
            self.messages = types.SimpleNamespace(create=self._create)

        def _create(self, **kw):
            calls["anthropic"] = kw
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text="# Claude report")])

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_OpenAI))
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_Anthropic))
    return calls


def test_scout(monkeypatch):
    from scout.__main__ import run

    games = data.load("games", True)
    club = data.short_name(games[(games.competition_id == "GB1")].home_club_name.iloc[0])
    needs, shortlist, report = run(club, budget=40e6, max_age=28, needs=2, llm="none", synthetic=True, quiet=True)
    assert len(needs) == 8 and len(shortlist) > 0
    assert shortlist.market_value_in_eur.le(40e6).all() and shortlist.age.le(28).all()
    assert "Scouting report" in report

    calls = _fake_llm_modules(monkeypatch)
    _, _, report = run(club, budget=40e6, needs=2, llm="openai", synthetic=True, quiet=True)
    assert report == "# OpenAI report" and "shortlist" in calls["openai"]["messages"][1]["content"]
    _, _, report = run(club, budget=40e6, needs=2, llm="anthropic", synthetic=True, quiet=True)
    assert report == "# Claude report" and calls["anthropic"]["system"]
