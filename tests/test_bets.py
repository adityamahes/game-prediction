import pandas as pd

from bets.__main__ import american, decimal, parse_odds, settle


def test_prices():
    assert american("+444") == 444 and american("-598") == -598 and american("EVEN") == 100 and american(None) is None
    assert abs(decimal(150) - 2.5) < 1e-9 and abs(decimal(-200) - 1.5) < 1e-9
    d = {"items": [{"provider": {"name": "Bet 365"}, "homeTeamOdds": {"odds": {"value": 1.5}}},
                   {"provider": {"name": "DraftKings"}, "homeTeamOdds": {"moneyLine": -500, "close": {"moneyLine": {"american": "-450"}}},
                    "awayTeamOdds": {"moneyLine": 1400}, "drawOdds": {"moneyLine": 600.0}, "close": {"draw": {"american": "+650"}}}]}
    o = parse_odds(d)
    assert o == dict(provider="DraftKings", ml_home=-450, ml_draw=650, ml_away=1400)


def test_settle():
    t = pd.Timestamp("2026-12-01", tz="UTC")
    games = pd.DataFrame([
        dict(league="premier-league", event_id=1, when=t, home="A", away="B", p_home=.6, p_draw=.25, p_away=.15, status="scored",
             round="Group Stage", score="2-0", result=0, backfilled=False),
        dict(league="premier-league", event_id=2, when=t, home="C", away="D", p_home=.5, p_draw=.3, p_away=.2, status="scored",
             round="Group Stage", score="0-0", result=1, backfilled=False),
        dict(league="champions-league", event_id=3, when=t, home="E", away="F", p_home=.5, p_draw=.25, p_away=.25, status="scored",
             round="Round of 16", score="2-1", result=0, backfilled=False),  # won in extra time: a draw after 90
        dict(league="nba", event_id=4, when=t, home="G", away="H", p_home=.3, p_draw=float("nan"), p_away=.7, status="scored",
             round="regular", score="100-110", result=2, backfilled=True),
        dict(league="nba", event_id=5, when=t, home="I", away="J", p_home=.6, p_draw=float("nan"), p_away=.4, status="open",
             round="regular", score="", result=float("nan"), backfilled=False),
    ])
    odds = pd.DataFrame([
        dict(league="premier-league", event_id=1, provider="DK", ml_home=-150, ml_draw=250, ml_away=400, after_90=None),
        dict(league="premier-league", event_id=2, provider="DK", ml_home=100, ml_draw=220, ml_away=300, after_90=None),
        dict(league="champions-league", event_id=3, provider="DK", ml_home=120, ml_draw=240, ml_away=220, after_90=True),
        dict(league="nba", event_id=4, provider="DK", ml_home=200, ml_draw=None, ml_away=-250, after_90=None),
    ])
    b = settle(games, odds).set_index("event_id")
    assert len(b) == 4  # the open game is not settled
    assert b.loc[1, "won"] and abs(b.loc[1, "cashed"] - 166.67) < .01
    assert not b.loc[2, "won"] and b.loc[2, "profit"] == -100
    assert not b.loc[3, "won"]  # home win after extra time loses the 90-minute bet
    assert b.loc[4, "won"] and b.loc[4, "cashed"] == 140.0 and b.loc[4, "pick_name"] == "H"
    # value only: game 2's draw at +220 (0.3 * 3.2 = 0.96) is not value; home at +100 (0.5 * 2 = 1.0) is not either
    assert not b.loc[2, "v_bet"] and b.loc[2, "v_profit"] == 0
