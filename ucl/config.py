"""Constants shared by the Champions League system."""
from __future__ import annotations

import os
from pathlib import Path

from common.data import ROOT

UCL = "CL"  # Transfermarkt competition id for the Champions League
EUROPEAN = ["CL", "CLQ", "EL", "ELQ", "UCOL", "ECLQ", "USC"]

# ESPN league slug -> Transfermarkt competition id
ESPN_LEAGUES = {
    "uefa.champions": "CL", "uefa.champions_qual": "CLQ", "uefa.europa": "EL", "uefa.europa_qual": "ELQ",
    "uefa.europa.conf": "UCOL", "uefa.europa.conf_qual": "ECLQ", "uefa.super_cup": "USC",
    "eng.1": "GB1", "esp.1": "ES1", "ita.1": "IT1", "ger.1": "L1", "fra.1": "FR1", "por.1": "PO1",
    "ned.1": "NL1", "bel.1": "BE1", "tur.1": "TR1", "sco.1": "SC1", "rus.1": "RU1", "ukr.1": "UKR1",
    "gre.1": "GR1", "den.1": "DK1", "aut.1": "A1", "sui.1": "C1", "cze.1": "TS1", "nor.1": "NO1",
    "swe.1": "SE1", "pol.1": "PL1", "rou.1": "RO1", "srb.1": "SER1", "cro.1": "KR1",
}

# State that the learning loop keeps between runs (committed to the repo by the workflow)
STATE_DIR = Path(os.environ.get("UCL_STATE_DIR", ROOT / "state"))
LIVE_EVENTS = STATE_DIR / "live_events.csv"
TEAM_MAP = STATE_DIR / "team_map.csv"
LEDGER = STATE_DIR / "ledger.csv"
PREDICTIONS = STATE_DIR / "predictions.csv"
MODEL_CONFIG = STATE_DIR / "model_config.json"
REPORT = STATE_DIR / "REPORT.md"
BACKTEST = STATE_DIR / "backtest.json"
OOF = STATE_DIR / "backtest_predictions.csv"  # out-of-sample backtest predictions, used for calibration
ELO_TABLE = STATE_DIR / "elo_ratings.csv"
TEAM_ALIASES = ROOT / "ucl" / "team_aliases.csv"  # manual ESPN -> Transfermarkt fixes

NEW_CLUB_OFFSET = 50_000_000  # ids for clubs that only exist in the live feed: offset + ESPN team id
