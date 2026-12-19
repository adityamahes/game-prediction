"""NBA game predictions on the same principles as the football models.

Features (all from before tip-off):
  elo        538-style Elo with margin of victory: K 20, home court 100 points, 25% regression to the
             mean between seasons
  season     win share and point differential so far this season (shrunk towards average early on),
             the home side's record at home and the away side's on the road
  form       last 10 games: average margin and wins
  rest       days since the last game, back-to-backs, games in the last 7 days
  h2h        meetings over the last two seasons: average margin for the home side
  playoffs   regular season or play-offs

Models (chosen by walk-forward backtest on the last three finished seasons):
  elo_only   logistic regression on the Elo win chance (the baseline)
  logistic   logistic regression on every feature
  margin     ridge regression on the points margin; win chance = Normal CDF(margin / sigma)
  boosted    gradient-boosted trees (XGBoost)
  ensemble   average of logistic, margin and boosted
"""
from __future__ import annotations

import json
import math
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nba.data import DIR, EAST

ELO = dict(k=20.0, home=100.0, carry=0.75, mean=1505.0)
FEATURE_GROUPS = {
    "elo": ["elo_diff", "elo_prob", "home_elo", "away_elo"],
    "season": ["home_win_pct", "away_win_pct", "home_pd", "away_pd", "home_home_pct", "away_road_pct", "pd_diff"],
    "form": ["home_l10_margin", "away_l10_margin", "home_l10_wins", "away_l10_wins", "form_diff"],
    "rest": ["home_rest", "away_rest", "home_b2b", "away_b2b", "home_g7", "away_g7", "rest_diff"],
    "h2h": ["h2h_n", "h2h_margin"],
    "playoffs": ["playoffs", "neutral"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
CANDIDATES = ["elo_only", "logistic", "margin", "boosted", "ensemble"]
CONFIG = DIR / "model_config.json"


def elo_expect(diff: float) -> float:
    return 1 / (1 + 10 ** (-diff / 400))


def build(games: pd.DataFrame, elo: dict = ELO) -> tuple[pd.DataFrame, dict]:
    """One pass in date order; a feature row per game (played or not), built before its result is known."""
    g = games.sort_values("date").reset_index(drop=True)
    g["when"] = pd.to_datetime(g.date, utc=True)
    rating: dict[int, float] = defaultdict(lambda: elo["mean"])
    season_of: dict[int, int] = {}
    rec = defaultdict(lambda: [0, 0, 0.0, 0, 0, 0, 0])  # (team, season) -> games, wins, pd, home g, home w, road g, road w
    last10: dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
    dates: dict[int, deque] = defaultdict(lambda: deque(maxlen=8))
    meet: dict[frozenset, deque] = defaultdict(lambda: deque(maxlen=8))
    rows = []
    for r in g.itertuples():
        h, a, s = r.home_id, r.away_id, r.season
        for t in (h, a):
            if season_of.get(t) not in (None, s):  # new season: regress towards the mean
                rating[t] = elo["carry"] * rating[t] + (1 - elo["carry"]) * elo["mean"]
            season_of[t] = s
        neutral = bool(r.neutral)
        hadv = 0.0 if neutral else elo["home"]
        diff = rating[h] - rating[a] + hadv
        row = dict(event_id=r.event_id, date=r.when, season=s, season_type=r.season_type, home_id=h, away_id=a,
                   home_elo=rating[h], away_elo=rating[a], elo_diff=diff, elo_prob=elo_expect(diff),
                   playoffs=int(r.season_type != 2), neutral=int(neutral))
        for side, t in (("home", h), ("away", a)):
            gm, w, pdsum, hg, hw, rg, rw = rec[(t, s)]
            row[f"{side}_win_pct"] = (w + 2) / (gm + 4)
            row[f"{side}_pd"] = pdsum / (gm + 3)
            l10 = last10[t]
            row[f"{side}_l10_margin"] = np.mean([x[1] for x in l10]) if len(l10) >= 3 else np.nan
            row[f"{side}_l10_wins"] = sum(x[0] for x in l10) if len(l10) >= 3 else np.nan
            ds = dates[t]
            rest = (r.when - ds[-1]).total_seconds() / 86400 if ds else np.nan
            row[f"{side}_rest"] = min(rest, 5) if rest == rest else np.nan
            row[f"{side}_b2b"] = float(rest == rest and rest < 1.6)
            row[f"{side}_g7"] = sum((r.when - d).days < 7 for d in ds)
        gm, w, pdsum, hg, hw, rg, rw = rec[(h, s)]
        row["home_home_pct"] = (hw + 1) / (hg + 2)
        gm, w, pdsum, hg, hw, rg, rw = rec[(a, s)]
        row["away_road_pct"] = (rw + 1) / (rg + 2)
        row["pd_diff"] = row["home_pd"] - row["away_pd"]
        row["form_diff"] = (row["home_l10_margin"] - row["away_l10_margin"]) if len(last10[h]) >= 3 and len(last10[a]) >= 3 else np.nan
        row["rest_diff"] = (row["home_rest"] - row["away_rest"]) if row["home_rest"] == row["home_rest"] and row["away_rest"] == row["away_rest"] else np.nan
        mt = [m for m in meet[frozenset((h, a))] if s - m[0] <= 1]
        row["h2h_n"] = len(mt)
        row["h2h_margin"] = np.mean([m[2] if m[1] == h else -m[2] for m in mt]) if mt else np.nan
        played = r.state == "post" and r.home_score == r.home_score
        if played:
            margin = r.home_score - r.away_score
            row.update(margin=margin, home_win=int(margin > 0), home_score=r.home_score, away_score=r.away_score)
            # Elo update with the 538 margin-of-victory multiplier
            win_diff = diff if margin > 0 else -diff
            mult = ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * win_diff)
            shift = elo["k"] * mult * ((margin > 0) - elo_expect(diff))
            rating[h] += shift
            rating[a] -= shift
            for t, m, home in ((h, margin, True), (a, -margin, False)):
                c = rec[(t, s)]
                c[0] += 1; c[1] += m > 0; c[2] += m
                if not neutral:
                    if home:
                        c[3] += 1; c[4] += m > 0
                    else:
                        c[5] += 1; c[6] += m > 0
                last10[t].append((int(m > 0), m))
            meet[frozenset((h, a))].append((s, h, margin))
        else:
            row.update(margin=np.nan, home_win=np.nan, home_score=np.nan, away_score=np.nan)
        for t in (h, a):  # scheduled games count too: the fixture list is known in advance
            dates[t].append(r.when)
        rows.append(row)
    return pd.DataFrame(rows), dict(rating)


# ------------------------------------------------------------------ models
def _pipe(est):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


class EloOnly:
    def fit(self, X, y, w=None, margin=None):
        z = np.log(X[["elo_prob"]].clip(0.01, 0.99) / (1 - X[["elo_prob"]].clip(0.01, 0.99)))
        self.m = LogisticRegression(C=10.0).fit(z, y, sample_weight=w)
        return self

    def proba(self, X):
        z = np.log(X[["elo_prob"]].clip(0.01, 0.99) / (1 - X[["elo_prob"]].clip(0.01, 0.99)))
        return self.m.predict_proba(z)[:, 1]


class Logistic:
    def __init__(self, features, C: float = 0.1):
        self.features, self.m = features, _pipe(LogisticRegression(C=C, max_iter=3000))

    def fit(self, X, y, w=None, margin=None):
        self.m.fit(X[self.features], y, logisticregression__sample_weight=w)
        return self

    def proba(self, X):
        return self.m.predict_proba(X[self.features])[:, 1]


class Margin:
    """Ridge regression on the points margin; the win chance comes from the spread of its errors."""

    def __init__(self, features, alpha: float = 10.0):
        self.features, self.m = features, _pipe(Ridge(alpha=alpha))

    def fit(self, X, y, w=None, margin=None):
        self.m.fit(X[self.features], margin, ridge__sample_weight=w)
        self.sigma = float(np.std(margin - self.m.predict(X[self.features])))
        return self

    def expected_margin(self, X):
        return self.m.predict(X[self.features])

    def proba(self, X):
        return norm.cdf(self.expected_margin(X) / self.sigma)


class Boosted:
    def __init__(self, features, **params):
        self.features = features
        p = {**dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=20, reg_lambda=5.0), **params}
        try:
            from xgboost import XGBClassifier

            self.m = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=0, **p)
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.m = HistGradientBoostingClassifier(max_iter=p["n_estimators"], max_depth=p["max_depth"],
                                                    learning_rate=p["learning_rate"], random_state=0)

    def fit(self, X, y, w=None, margin=None):
        self.m.fit(X[self.features].astype(float), y, sample_weight=w)
        return self

    def proba(self, X):
        return self.m.predict_proba(X[self.features].astype(float))[:, 1]


class Ensemble:
    def __init__(self, features, **params):
        self.parts = [Logistic(features), Margin(features), Boosted(features)]

    def fit(self, X, y, w=None, margin=None):
        for p in self.parts:
            p.fit(X, y, w, margin)
        return self

    def expected_margin(self, X):
        return self.parts[1].expected_margin(X)

    def proba(self, X):
        return np.mean([p.proba(X) for p in self.parts], axis=0)


def make(name: str, features=FEATURES, params: dict | None = None):
    params = params or {}
    return {"elo_only": lambda: EloOnly(), "logistic": lambda: Logistic(features, **params),
            "margin": lambda: Margin(features, **params), "boosted": lambda: Boosted(features, **params),
            "ensemble": lambda: Ensemble(features)}[name]()


def metrics(p, y) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, int)
    return dict(n=int(len(y)), accuracy=float(np.mean((p > 0.5) == y)),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), brier=float(np.mean((p - y) ** 2)))


def fit_calibration(p, y) -> dict:
    """Platt scaling on the log-odds: p' = sigmoid(a * logit(p) + b)."""
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=100.0).fit(z, np.asarray(y, int))
    return dict(a=float(m.coef_[0, 0]), b=float(m.intercept_[0]))


def calibrate(p, cal: dict | None):
    if not cal:
        return np.asarray(p, float)
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return 1 / (1 + np.exp(-(cal["a"] * np.log(p / (1 - p)) + cal["b"])))


def train(feats, cfg, end: pd.Timestamp, first_season: int):
    rows = feats[feats.home_win.notna() & (feats.date < end) & (feats.season >= first_season)]
    w = None
    if cfg.get("half_life"):
        age = (end - rows.date).dt.days.clip(lower=0) / 365.25
        w = (0.5 ** (age / cfg["half_life"])).values
    model = make(cfg["model"], cfg.get("features", FEATURES), cfg.get("params"))
    model.fit(rows, rows.home_win.astype(int), w, rows.margin.values)
    mm = model if hasattr(model, "expected_margin") else Margin(cfg.get("features", FEATURES)).fit(
        rows, rows.home_win.astype(int), w, rows.margin.values)
    return model, mm, len(rows)


def complete_seasons(feats) -> list[int]:
    cur = int(feats.season.max())
    n = feats[feats.home_win.notna()].groupby("season").size()
    return [int(s) for s, k in n.items() if s < cur and k >= 600]


def tune(feats, folds: int = 3, verbose=True) -> dict:
    seasons = complete_seasons(feats)[-folds:]
    grid = [dict(model=m, lookback=lb, half_life=hl, params=p) for m in CANDIDATES for lb in (4, 7)
            for hl in (None, 2.0) for p in ({"logistic": [{"C": 0.03}, {"C": 0.3}], "margin": [{"alpha": 3.0}, {"alpha": 30.0}],
                                             "boosted": [{}, {"max_depth": 2, "n_estimators": 500}]}.get(m, [None]))
            if not (m == "elo_only" and (lb, hl) != (4, None))]
    res, oof = [], {}
    for i, c in enumerate(grid):
        c = dict(c, features=FEATURES)
        P, Y = [], []
        for s in seasons:
            test = feats[(feats.season == s) & feats.home_win.notna()]
            model, *_ = train(feats, c, test.date.min(), s - c["lookback"])
            P.append(model.proba(test)); Y.append(test.home_win.astype(int).values)
        p, y = np.concatenate(P), np.concatenate(Y)
        res.append(dict(i=i, model=c["model"], lookback=c["lookback"], half_life=c["half_life"],
                        params=c["params"], **metrics(p, y)))
        oof[i] = (p, y)
    table = pd.DataFrame(res).sort_values("log_loss")
    best = table.iloc[0]
    cfg = dict(grid[int(best.i)], features=FEATURES)
    p, y = oof[int(best.i)]
    cfg["calibration"] = fit_calibration(p, y)
    cfg["backtest_metrics"] = {k: float(best[k]) for k in ("n", "accuracy", "log_loss", "brier")}
    cfg["test_seasons"] = seasons
    cfg["elo"] = ELO
    cfg["backtest"] = [dict(model=r.model, lookback=int(r.lookback), half_life=None if pd.isna(r.half_life) else r.half_life,
                            params=r.params, log_loss=round(r.log_loss, 4), accuracy=round(r.accuracy, 4))
                       for r in table.head(12).itertuples()]
    elo_row = table[table.model == "elo_only"].iloc[0]
    cfg["elo_baseline"] = dict(accuracy=float(elo_row.accuracy), log_loss=float(elo_row.log_loss))
    CONFIG.write_text(json.dumps(cfg, indent=1, default=float))
    if verbose:
        print(f"  NBA backtest on {seasons} ({int(best.n)} games):")
        print(table[["model", "lookback", "half_life", "params", "accuracy", "log_loss"]].head(8).round(4).to_string(index=False))
    return cfg


def load_config() -> dict | None:
    return json.loads(CONFIG.read_text()) if CONFIG.exists() else None


# ------------------------------------------------------------------ season simulation
def series_prob(p_home_game: float, p_away_game: float) -> float:
    """P(team with home court wins a best-of-7, 2-2-1-1-1), from its win chance at home and away."""
    seq = [p_home_game] * 2 + [p_away_game] * 2 + [p_home_game, p_away_game, p_home_game]
    probs = {(0, 0): 1.0}
    win = 0.0
    for p in seq:
        nxt = defaultdict(float)
        for (w, l), q in probs.items():
            if w == 4 or l == 4:
                continue
            nxt[(w + 1, l)] += q * p
            nxt[(w, l + 1)] += q * (1 - p)
        probs = nxt
        win += sum(q for (w, l), q in probs.items() if w == 4)
        probs = {k: v for k, v in probs.items() if k[0] < 4 and k[1] < 4}
    return win


def simulate(feats, games, model, cal, ratings, n=5000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    season = int(games.season.max())
    reg = games[(games.season == season) & (games.season_type == 2)]
    teams = sorted(set(reg.home_id) | set(reg.away_id))
    idx = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    info = {}
    for r in reg.itertuples():
        info[r.home_id] = (r.home, r.home_short, r.home_abbr)
        info[r.away_id] = (r.away, r.away_short, r.away_abbr)
    done = reg[reg.state == "post"]
    wins = np.zeros(T); played = np.zeros(T)
    for r in done.itertuples():
        hw = r.home_score > r.away_score
        wins[idx[r.home_id]] += hw; wins[idx[r.away_id]] += 1 - hw
        played[idx[r.home_id]] += 1; played[idx[r.away_id]] += 1
    rem = feats[(feats.season == season) & (feats.season_type == 2) & feats.home_win.isna()]
    W = np.tile(wins, (n, 1))
    if len(rem):
        p = calibrate(model.proba(rem), cal)
        draws = rng.random((n, len(rem))) < p
        hi = np.array([idx[t] for t in rem.home_id]); ai = np.array([idx[t] for t in rem.away_id])
        np.add.at(W.T, hi, draws.T)
        np.add.at(W.T, ai, (~draws).T)
    # play-offs: Elo with home court; per-game chance at home / away, then the exact series chance
    elo = np.array([ratings.get(t, ELO["mean"]) for t in teams])
    def game(i, j, home=True):
        return elo_expect(elo[i] - elo[j] + (ELO["home"] if home else -ELO["home"]))
    S = np.array([[series_prob(game(i, j, True), game(i, j, False)) if i != j else 0.5 for j in range(T)] for i in range(T)])
    conf = np.array([1 if info[t][2] in EAST else 0 for t in teams])
    top6 = np.zeros(T); playin = np.zeros(T); playoffs = np.zeros(T); r2 = np.zeros(T); cf = np.zeros(T)
    finals = np.zeros(T); title = np.zeros(T); seedsum = np.zeros(T)
    noise = rng.random((n, T)) * 0.01
    for k in range(n):
        champs = []
        for c in (1, 0):
            members = np.where(conf == c)[0]
            order = members[np.argsort(-(W[k, members] + noise[k, members]))]
            seedsum[order] += np.arange(1, len(order) + 1)
            top6[order[:6]] += 1
            playin[order[6:10]] += 1
            s7, s8, s9, s10 = order[6:10]
            w78 = s7 if rng.random() < game(s7, s8) else s8
            l78 = s8 if w78 == s7 else s7
            w910 = s9 if rng.random() < game(s9, s10) else s10
            last = l78 if rng.random() < game(l78, w910) else w910
            seeds = list(order[:6]) + [w78, last]
            playoffs[seeds] += 1
            def series(i, j):  # i has home court
                return i if rng.random() < S[i, j] else j
            q = [series(seeds[0], seeds[7]), series(seeds[3], seeds[4]), series(seeds[2], seeds[5]), series(seeds[1], seeds[6])]
            r2[q] += 1
            def better(i, j):
                return (i, j) if W[k, i] + noise[k, i] >= W[k, j] + noise[k, j] else (j, i)
            s1 = series(*better(q[0], q[1])); s2 = series(*better(q[2], q[3]))
            cf[[s1, s2]] += 1
            champ = series(*better(s1, s2))
            finals[champ] += 1
            champs.append(champ)
        title[series(*better(champs[0], champs[1]))] += 1
    out = pd.DataFrame(dict(team_id=teams, team=[info[t][0] for t in teams], short=[info[t][1] for t in teams],
                            abbr=[info[t][2] for t in teams], conference=np.where(conf == 1, "East", "West"),
                            played=played.astype(int), wins=wins.astype(int), losses=(played - wins).astype(int),
                            exp_wins=W.mean(0).round(1), exp_seed=(seedsum / n).round(1), top6=top6 / n,
                            playin=playin / n, playoffs=playoffs / n, second_round=r2 / n, conf_finals=cf / n,
                            finals=finals / n, title=title / n, elo=elo.round(0), remaining=len(rem)))
    return out.sort_values("title", ascending=False)
