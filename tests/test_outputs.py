"""Dashboard and Telegram alerts, from fabricated state files (no network)."""
import importlib
import json
from datetime import datetime, timezone

import pandas as pd
import pytest


@pytest.fixture()
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("UCL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NOTIFY_DIR", str(tmp_path / "notify"))
    import ucl.config
    importlib.reload(ucl.config)
    s = tmp_path / "state"
    (s / "transfers").mkdir(parents=True)
    pd.DataFrame([dict(game_id=-1, date="2027-01-19", kickoff="2027-01-19 20:00:00", home="Inter", away="Liverpool",
                       p_home=0.49, p_draw=0.15, p_away=0.36, xg_home=1.7, xg_away=1.3, likely_score="1-1", pick="home win")]
                 ).to_csv(s / "predictions.csv", index=False)
    pd.DataFrame([dict(game_id=-2, date="2027-01-18", home="Arsenal", away="Real Madrid", p_home=0.5, p_draw=0.2, p_away=0.3,
                       elo_log_loss=1.0, log_loss=0.7, status="scored", result=0, correct=1.0, home_goals=2, away_goals=1,
                       model="ensemble"),
                  dict(game_id=-3, date="2026-12-09", home="Lens", away="Bodo/Glimt", p_home=0.3, p_draw=0.2, p_away=0.5,
                       elo_log_loss=1.2, log_loss=1.2, status="scored", result=0, correct=0.0, home_goals=4, away_goals=0,
                       model="ensemble (backfilled)")]).to_csv(s / "ledger.csv", index=False)
    pd.DataFrame([dict(club="Barcelona", points=15, played=6, top8=1.0, playoff=0, out=0, reach_qf=0.86, reach_final=0.44, win=0.25)]
                 ).to_csv(s / "season_simulation.csv", index=False)
    pd.DataFrame([dict(club="Barcelona", elo=1935, in_ucl=True)]).to_csv(s / "elo_ratings.csv", index=False)
    pd.DataFrame([dict(name="A Player", club="Arsenal", age=19, value=3e7, pred_value=6e7, pred_change=0.69, p_move=0.3,
                       snapshot="2026-06-12")]).to_csv(s / "transfers" / "value_forecast.csv", index=False)
    (s / "model_config.json").write_text(json.dumps(dict(model="ensemble", backtest_metrics=dict(n=753, accuracy=0.598, log_loss=0.9))))
    return s


def test_dashboard(state):
    import dashboard.build as b
    importlib.reload(b)
    html = b.build().read_text()
    assert "Inter" in html and "Barcelona" in html and "A Player" in html and "__DATA__" not in html


def test_telegram(state, monkeypatch):
    import notify.telegram as t
    importlib.reload(t)
    calls = []

    def fake_api(token, method, **p):
        calls.append((method, p))
        if method == "getUpdates":
            return {"result": [{"message": {"chat": {"id": 42, "type": "private"}}}]}
        return {"ok": True}

    monkeypatch.setattr(t, "api", fake_api)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    assert t.main() == []  # no token: does nothing
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    sent = t.main(datetime(2027, 1, 19, 7, 0, tzinfo=timezone.utc))
    assert len(sent) == 3  # hello, tonight's preview, the live result (not the replayed one)
    assert "Inter" in sent[1] and "Arsenal 2-1 Real Madrid" in sent[2] and "Lens" not in sent[2]
    assert all(p["chat_id"] == 42 for m, p in calls if m == "sendMessage")
    assert t.main(datetime(2027, 1, 19, 13, 0, tzinfo=timezone.utc)) == []  # nothing is sent twice
