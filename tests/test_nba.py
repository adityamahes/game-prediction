"""NBA pipeline offline, on synthetic seasons."""
import importlib
import json

import pandas as pd


def test_nba_run(tmp_path, monkeypatch):
    monkeypatch.setenv("UCL_STATE_DIR", str(tmp_path))
    import ucl.config, nba.data, nba.engine, nba.__main__ as run
    for m in (ucl.config, nba.data, nba.engine, run):
        importlib.reload(m)
    run.main(["--synthetic", "--sims", "300"])
    d = tmp_path / "nba"
    cfg = json.loads((d / "model_config.json").read_text())
    assert cfg["backtest_metrics"]["log_loss"] < 0.693  # better than a coin flip
    sim = pd.read_csv(d / "simulation.csv")
    assert abs(sim.title.sum() - 1) < 1e-6 and abs(sim.playoffs.sum() - 16) < 1e-6
    preds = pd.read_csv(d / "predictions.csv")
    assert len(preds) and preds.p_home.between(0, 1).all()
    ledger = pd.read_csv(d / "ledger.csv")
    assert (ledger.status == "scored").any()


def test_series_prob():
    from nba.engine import series_prob
    assert abs(series_prob(0.5, 0.5) - 0.5) < 1e-9
    assert series_prob(0.7, 0.6) > 0.7
