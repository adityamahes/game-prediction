"""Tests for the player value analyzer and scout on synthetic data (no network or API keys needed).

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


def test_transfer_market(tmp_path, monkeypatch):
    monkeypatch.setenv("UCL_STATE_DIR", str(tmp_path))
    import importlib

    import transfer_market.__main__ as tmm
    import ucl.config

    importlib.reload(ucl.config)
    tmm = importlib.reload(tmm)
    out = tmm.main(["--synthetic", "--min-value", "100000"])
    assert out["value"]["mae_log"] < out["value"]["mae_no_change"]  # beats "value stays the same"
    fc = out["forecast"]
    assert len(fc) > 100 and fc.p_move.between(0, 1).all()
    assert (tmp_path / "transfers" / "REPORT.md").exists() and (tmp_path / "transfers" / "forecast_log.csv").exists()
