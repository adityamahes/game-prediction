"""The 'developer notes' on the dashboard: which model is behind each section, its settings,
what goes in, what comes out and how well it tested. Built from the saved configs, and
from the model objects themselves so the numbers can't drift from the code."""
from __future__ import annotations

import math

from ucl import features as F
from ucl import models as M

DESCRIBE = {
    "elo_only": "Multinomial logistic regression on the Elo difference alone (the baseline)",
    "logistic": "Multinomial logistic regression, L2-regularised",
    "boosted_trees": "Gradient-boosted decision trees (XGBoost), softmax over home / draw / away",
    "poisson_goals": "Two Poisson regressions (home goals, away goals), combined into a score grid",
    "dixon_coles": "Poisson goals with the Dixon-Coles low-score correction",
    "ensemble": "Average of logistic regression, Poisson goals and boosted trees",
    "ordered_logit": "Ordered logistic regression (home > draw > away on one latent scale)",
    "catboost": "CatBoost gradient-boosted trees",
    "knn": "k-nearest neighbours on rating features",
    "neural_net": "Small multi-layer perceptron with weight decay and early stopping",
    "stacked": "Weighted blend of several models, weights learned out-of-sample",
    "boosted_goals": "Gradient-boosted trees (Poisson objective) predicting each side's goals, turned into a score grid",
    "boosted_dixon_coles": "Boosted-tree goal predictions with the Dixon-Coles low-score correction",
}
GROUP_TEXT = {
    "elo": "Elo ratings of both clubs, their difference and the win expectancy it implies",
    "form": "Last 10 games: results against expectation, goals for and against",
    "squad_value": "Mean log market value of each club's last 5 line-ups (Transfermarkt)",
    "experience": "Champions League games and points per game over the last 3 seasons",
    "fatigue": "Days since each club's previous game (capped at 21)",
    "league": "Average Elo of each club's domestic league",
    "pi": "Pi-ratings: separate home and away strength, and the goal difference they predict",
    "stage": "Neutral venue, knockout tie, second leg and the first-leg goal difference",
    "team_sheet": "Points per game over the last 5, clean-sheet rate, the home side's record at home and the away "
                  "side's away (last 10 each), domestic league points per game and table position",
    "h2h": "Meetings in the last 8 years: how many, and the home side's points per game and goal difference",
    "lineup": "The starting XI: its market value, against the club's usual XI, and how many regulars are missing "
              "(injuries, suspensions, rotation). Before line-ups are out: the last XI minus players ESPN lists injured",
}
WANTED = ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "min_child_weight",
          "reg_lambda", "objective", "C", "max_iter", "alpha", "n_neighbors", "weights", "hidden_layer_sizes",
          "iterations", "depth", "l2_leaf_reg", "max_iter", "min_samples_leaf", "l2_regularization"]


def _clean(v):
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 4)
    return v


def _est_params(est) -> dict:
    if hasattr(est, "steps"):
        prefix = " → ".join(type(s).__name__ for _, s in est.steps[:-1])
        est = est.steps[-1][1]
    else:
        prefix = ""
    try:
        p = est.get_params()
    except Exception:
        return {}
    out = {k: _clean(p[k]) for k in WANTED if k in p and p[k] is not None and not callable(p[k])}
    out = {"estimator": type(est).__name__, **out}
    if prefix:
        out["preprocessing"] = prefix
    return out


def model_params(model) -> list[dict]:
    """One dict of settings per underlying estimator."""
    parts = getattr(model, "parts", None)
    if parts and not isinstance(parts[0], str):
        return [p for m in parts for p in model_params(m)]
    out = []
    for attr in ("m", "mh", "ma", "model", "clf", "net"):
        est = getattr(model, attr, None)
        if est is not None and (hasattr(est, "get_params") or hasattr(est, "steps")):
            d = _est_params(est)
            if attr in ("mh", "ma"):
                d["part"] = "home goals" if attr == "mh" else "away goals"
            out.append(d)
    if hasattr(model, "draw_boost"):
        out.append({"estimator": "draw adjustment", "fitted": "log-scale boost to the draw cells, fitted on training data"})
    return out or [{"estimator": type(model).__name__}]


def feature_groups(features: list[str]) -> list[dict]:
    out = []
    for g, cols in F.FEATURE_GROUPS.items():
        used = [c for c in cols if c in features]
        if used:
            out.append(dict(group=g, what=GROUP_TEXT.get(g, ""), columns=used))
    rest = [f for f in features if not any(f in c for c in F.FEATURE_GROUPS.values())]
    if rest:
        out.append(dict(group="other", what="Competition flags", columns=rest))
    return out


def match_model(cfg: dict, trained_on: int | None, scope_text: str, backtest_rows: list[dict] | None,
                elo: dict | None) -> dict:
    name = cfg["model"]
    features = cfg.get("features") or F.FEATURES
    try:
        model = M.make(name, features, cfg.get("stack"), cfg.get("params"))
        params = model_params(model)
    except Exception:
        params = []
    cal = cfg.get("calibration") or {}
    bt = cfg.get("backtest_metrics") or {}
    d = dict(
        title="Match model",
        model=name, description=DESCRIBE.get(name, name), params=([{"estimator": "chosen settings", **{k: str(v) for k, v in
                                                                      (cfg.get("params") or {}).items()}}] if cfg.get("params") else []) + params,
        inputs=feature_groups(features), n_inputs=len(features),
        output=["P(home win), P(draw), P(away win), summing to 1",
                "Expected goals for each side (Poisson regression) → likeliest score",
                f"Calibrated: probabilities^(1/T), T = {cal.get('temperature', 1):.3f}, then draw shift "
                f"{cal.get('draw_shift', 0):+.3f} on the log scale" if cal else "No calibration layer yet"],
        training=dict(scope=scope_text + (" (pooled with the other big leagues' games)" if cfg.get("scope") in ("top5", "euro_top5") else ""),
                      seasons=cfg.get("lookback"),
                      recency=f"weights halve every {cfg['half_life']:g} seasons" if cfg.get("half_life") else "all games weigh the same",
                      games=trained_on, refit="after every learning run (every hour on match days)"),
        validation=dict(method="walk-forward: each test season predicted by a model trained only on earlier seasons",
                        seasons=cfg.get("test_seasons"), games=bt.get("n"),
                        accuracy=_clean(bt.get("accuracy")), log_loss=_clean(bt.get("log_loss")), rps=_clean(bt.get("rps"))),
    )
    if backtest_rows:
        d["compared"] = [dict(model=r["model"], log_loss=_clean(r.get("log_loss")), accuracy=_clean(r.get("accuracy")),
                              lookback=r.get("lookback"), half_life=_clean(r.get("half_life")))
                         for r in backtest_rows][:8]
    if elo:
        d["elo"] = {k: _clean(v) for k, v in elo.items()}
    return d


def ucl_outlook(sims: int) -> dict:
    return dict(title="Season simulation", model="Monte Carlo", description=f"{sims:,} simulated seasons",
                params=[dict(estimator="simulation", runs=sims, seed=0, league_phase="36 clubs, 8 games each",
                             ranking="points, then goal difference, then goals scored",
                             knockouts="seeded bracket (9 v 24, 10 v 23 …), two legs, neutral final")],
                inputs=[dict(group="league phase", what="Each remaining game: home and away goals drawn from Poisson "
                             "distributions around the match model's expected goals", columns=["xg_home", "xg_away"]),
                        dict(group="knockouts", what="Not-yet-known ties: expected goals from a Poisson regression on "
                             "the Elo difference and home advantage (EloGoals)", columns=["elo_diff", "home"])],
                output=["Per club: chance of top 8, play-off, elimination, each knockout round, and the title"],
                caveat="The real knockout draw has randomness this bracket leaves out.")


def league_outlook(sims: int, info: dict) -> dict:
    return dict(title="Table simulation", model="Monte Carlo", description=f"{sims:,} simulated seasons",
                params=[dict(estimator="simulation", runs=sims, seed=0,
                             ranking="points, then goal difference, then goals scored")],
                inputs=[dict(group="current table", what="Points, goal difference and goals so far", columns=["points", "gd", "gf"]),
                        dict(group="remaining fixtures", what="Goals drawn from Poisson distributions around the league "
                             "model's expected goals for every fixture left", columns=["xg_home", "xg_away"])],
                output=[f"Per club: chance of the title, the top {info['europe']}, relegation (bottom {info['relegated']}), "
                        "expected points and finishing place"])


def record(comp_name: str) -> dict:
    return dict(title="Track record", model="Prediction ledger", description="Every prediction logged before kickoff, scored after",
                params=[dict(estimator="scoring", correct="highest of the three probabilities matched the result",
                             log_loss="−ln(probability given to what happened); 1.099 = guessing a third each",
                             baseline="Elo-only logistic regression, logged alongside every prediction")],
                inputs=[dict(group="ledger", what=f"This season's {comp_name} games", columns=["p_home", "p_draw", "p_away", "result"])],
                output=["Share called right, mean log loss vs the Elo baseline, biggest misses"],
                caveat="Games played before the system went live were replayed week by week, each trained only on games "
                       "before it (marked 'backfilled'). These count, but they are not live calls.")


def transfers(metrics: dict | None) -> dict:
    from transfer_market.__main__ import move_model, value_model
    from transfer_market.features import CATEGORICAL, NUMERIC

    m = metrics or {}
    v, mv = m.get("value") or {}, m.get("move") or {}
    return dict(title="Transfer market models", model="value + move", description="Two gradient-boosted models on "
                "player snapshots every 1 January and 1 July since 2014",
                params=[dict(part="value in 12 months (log)", **_est_params(value_model())),
                        dict(part="changes club within 12 months", **_est_params(move_model()))],
                inputs=[dict(group="player", what="Value, momentum, age, minutes, goal involvements, club strength, "
                             "time at club, recent moves, position, league", columns=NUMERIC + CATEGORICAL)],
                output=["Predicted market value in 12 months", "Probability of moving club within 12 months"],
                validation=dict(method=f"trained on snapshots before {m.get('backtest_snapshot', '?')}, tested on that one",
                                games=v.get("n"), value_error=f"median {100 * v['median_abs_pct_error']:.0f}% off" if v else None,
                                direction=_clean(v.get("direction_accuracy")), move_auc=_clean(mv.get("auc"))),
                caveat=f"Market values run to {m.get('data_date', '?')}; later moves are not in the data yet.")


def lineups() -> dict:
    return dict(title="Line-ups and best-known players", model="data, not a model", description="ESPN match data plus Transfermarkt values",
                params=[dict(estimator="sources", confirmed_xi="ESPN match summary, published about an hour before kickoff",
                             last_xi="the club's starting XI in its most recent game in any competition ESPN covers",
                             best_known="squad from ESPN, ranked by Transfermarkt market value (top 3)")],
                inputs=[], output=["Starting XI (confirmed when available), best-known players, a link to the match page"],
                caveat="The match models use the XI too (see the line-up inputs in the match model note). Until the "
                       "confirmed XI is out they use the club's last XI minus players listed injured, so predictions "
                       "can move about an hour before kickoff.")


NBA_GROUP_TEXT = {
    "elo": "538-style Elo with margin of victory (K 20, home court 100 points, 25% back to the mean each summer)",
    "season": "Win share and points margin so far this season, the home side's home record and the away side's road record",
    "form": "Last 10 games: average margin and wins",
    "rest": "Days since the last game, back-to-backs, games in the last 7 days",
    "h2h": "Meetings this season and last: how many, and the home side's average margin",
    "playoffs": "Play-off game, neutral court",
}
NBA_DESCRIBE = {
    "elo_only": "Logistic regression on the Elo win chance (the baseline)",
    "logistic": "Logistic regression on every input",
    "margin": "Ridge regression on the points margin; win chance = Normal CDF(margin / sigma)",
    "boosted": "Gradient-boosted decision trees (XGBoost)",
    "ensemble": "Average of logistic regression, the margin model and boosted trees",
}


def nba_model(cfg: dict, trained_on: int | None) -> dict:
    from nba import engine as E

    try:
        m = E.make(cfg["model"], cfg.get("features", E.FEATURES), cfg.get("params"))
        parts = getattr(m, "parts", None) or [m]
        params = [_est_params(p.m) for p in parts if hasattr(p, "m")]
    except Exception:
        params = []
    cal, bt, base = cfg.get("calibration") or {}, cfg.get("backtest_metrics") or {}, cfg.get("elo_baseline") or {}
    feats = cfg.get("features", E.FEATURES)
    return dict(
        title="Game model", model=cfg["model"], description=NBA_DESCRIBE.get(cfg["model"], cfg["model"]),
        params=([{"estimator": "chosen settings", **{k: str(v) for k, v in (cfg.get("params") or {}).items()}}]
                if cfg.get("params") else []) + params,
        inputs=[dict(group=g, what=NBA_GROUP_TEXT.get(g, ""), columns=[c for c in cols if c in feats])
                for g, cols in E.FEATURE_GROUPS.items()], n_inputs=len(feats),
        output=["P(home win); the away side gets the rest (no draws)",
                "Expected points margin (ridge regression) → 'favoured by'",
                f"Calibrated with Platt scaling: sigmoid({cal.get('a', 1):.3f} × logit(p) {cal.get('b', 0):+.3f})" if cal else "No calibration yet"],
        training=dict(scope="NBA regular season, play-in and play-off games", seasons=cfg.get("lookback"),
                      recency=f"weights halve every {cfg['half_life']:g} seasons" if cfg.get("half_life") else "all games weigh the same",
                      games=trained_on, refit="every learning run (about every 20 minutes while games are on)"),
        validation=dict(method="walk-forward: each test season predicted by a model trained only on earlier seasons",
                        seasons=cfg.get("test_seasons"), games=bt.get("n"), accuracy=_clean(bt.get("accuracy")),
                        log_loss=_clean(bt.get("log_loss")), brier=_clean(bt.get("brier")),
                        elo_only=f"{base.get('accuracy', 0):.1%} / {base.get('log_loss', 0):.4f}" if base else None),
        compared=[dict(model=r["model"], log_loss=r["log_loss"], accuracy=r["accuracy"], lookback=r.get("lookback"),
                       half_life=r.get("half_life")) for r in (cfg.get("backtest") or [])[:8]],
        elo={k: _clean(v) for k, v in (cfg.get("elo") or {}).items()},
        caveat="Injuries are shown on the team sheets but are not a model input: there is no free history of who "
               "missed which game to train on.")


def nba_outlook(sims: int) -> dict:
    return dict(title="Season simulation", model="Monte Carlo", description=f"{sims:,} simulated seasons",
                params=[dict(estimator="simulation", runs=sims, seed=0,
                             regular_season="every game left, won with the game model's probability",
                             play_in="7 v 8 (winner is the 7 seed), 9 v 10, then the 7/8 loser v the 9/10 winner",
                             playoffs="best of seven, 2-2-1-1-1, home court to the better record; per-game chance from Elo")],
                inputs=[dict(group="standings", what="Wins so far", columns=["wins"]),
                        dict(group="games left", what="Game-model probabilities", columns=["p_home"]),
                        dict(group="play-offs", what="Current Elo ratings with home court", columns=["elo"])],
                output=["Per team: expected wins, top 6, play-in, play-offs, each round and the title"])


def bets(summary: dict) -> dict:
    t = summary.get("total") or {}
    return dict(title="Paper bets", model="$100 a game, closing price",
                description="A record of what flat $100 bets on the model's calls would have paid. No money is involved, "
                            "and the odds never go into any model",
                params=[dict(estimator="every pick", stake="$100", pick="the outcome the model rated most likely "
                             "in its last prediction before kickoff", settled="won: stake × decimal odds; lost: $0"),
                        dict(estimator="only when the model gave the pick a better chance than the odds did", stake="$100",
                             pick="the outcome with the highest model chance × decimal odds, bet only when that is above 1",
                             settled="same as above; games with no value bet cost nothing")],
                inputs=[dict(group="ledgers", what="Each competition's prediction ledger (home, draw and away chances, result)",
                             columns=["p_home", "p_draw", "p_away", "result"]),
                        dict(group="prices", what=summary.get("market", "DraftKings moneyline via ESPN") +
                             ". Football is the 90-minute three-way price; the NBA is two-way",
                             columns=["ml_home", "ml_draw", "ml_away"])],
                output=["Bets, wins, money staked and cashed out per competition, for the last 7, 30 or 90 days or the season",
                        "Running profit after every kickoff, one chart per competition, with each model change marked"],
                training=dict(bets=t.get("n"), replayed=t.get("replayed"), since=t.get("first"),
                              source="sports.core.api.espn.com …/competitions/{id}/odds, fetched after each final whistle"),
                caveat="The closing price includes the bookmaker's margin, so picking favourites at fair odds loses a few "
                       "percent by design. Games from before the system went live use the replayed predictions from the "
                       "track record. Games where ESPN kept no price are left out.")
