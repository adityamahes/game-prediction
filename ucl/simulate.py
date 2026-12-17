"""Monte Carlo of the rest of the current Champions League season.

League phase (2024+ format, 36 teams): remaining fixtures are simulated with
the main model's goal expectations; the table is ranked on points, goal
difference, then goals scored. Places 1-8 go straight to the last 16, 9-24
play a two-legged knockout play-off, 25-36 are out.

Knockouts use the seeded bracket (9 v 24, 10 v 23, ...; play-off winners
meet 1-8; then a fixed path to a neutral final). The real draw has some
randomness between seeding pairs, so treat title odds as approximate.
Hypothetical knockout games use a goals model on Elo difference only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor


class EloGoals:
    """Expected goals from Elo difference (+ home advantage), for games without full features."""

    def fit(self, feats: pd.DataFrame):
        d = feats[feats.result.notna()]
        X = np.c_[d.elo_diff / 400, 1 - d.neutral]
        self.h = PoissonRegressor(alpha=1e-4).fit(X, d.home_club_goals)
        self.a = PoissonRegressor(alpha=1e-4).fit(X, d.away_club_goals)
        return self

    def lambdas(self, elo_h, elo_a, neutral=False):
        X = np.c_[np.atleast_1d((np.asarray(elo_h) - np.asarray(elo_a)) / 400),
                  np.full(np.size(elo_h), 0.0 if neutral else 1.0)]
        return self.h.predict(X), self.a.predict(X)


def simulate_season(feats: pd.DataFrame, season: int, upcoming_lambdas: pd.DataFrame, ratings: dict,
                    elo_goals: EloGoals, names: dict, n: int = 5000, seed: int = 0) -> pd.DataFrame | None:
    rng = np.random.default_rng(seed)
    cl = feats[(feats.competition_id == "CL") & (feats.season == season)]
    league = cl[cl["round"].astype(str).str.contains("Group|League", case=False, na=False)]
    teams = sorted(set(league.home_club_id) | set(league.away_club_id))
    if len(teams) < 30:  # old group format or not started: skip
        return None
    idx = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    pts = np.zeros((n, T)); gd = np.zeros((n, T)); gf = np.zeros((n, T))
    for r in league[league.result.notna()].itertuples():
        h, a, gh, ga = idx[r.home_club_id], idx[r.away_club_id], r.home_club_goals, r.away_club_goals
        pts[:, h] += 3 * (gh > ga) + (gh == ga); pts[:, a] += 3 * (ga > gh) + (gh == ga)
        gd[:, h] += gh - ga; gd[:, a] += ga - gh; gf[:, h] += gh; gf[:, a] += ga
    rem = league[league.result.isna()]
    lam = upcoming_lambdas.set_index("game_id") if len(upcoming_lambdas) else None
    for r in rem.itertuples():
        if lam is not None and r.game_id in lam.index:
            lh, la = lam.loc[r.game_id, ["xg_home", "xg_away"]]
        else:
            lh, la = (x[0] for x in elo_goals.lambdas(ratings[r.home_club_id], ratings[r.away_club_id]))
        gh, ga = rng.poisson(lh, n), rng.poisson(la, n)
        h, a = idx[r.home_club_id], idx[r.away_club_id]
        pts[:, h] += 3 * (gh > ga) + (gh == ga); pts[:, a] += 3 * (ga > gh) + (gh == ga)
        gd[:, h] += gh - ga; gd[:, a] += ga - gh; gf[:, h] += gh; gf[:, a] += ga
    score = pts * 1e6 + gd * 1e3 + gf + rng.random((n, T)) * 1e-3
    order = np.argsort(-score, axis=1)  # order[s, place] = team index
    place = np.empty_like(order); np.put_along_axis(place, order, np.arange(T)[None, :], axis=1)

    elo = np.array([ratings.get(t, 1500.0) for t in teams])

    def lam_fn(ia, ib, neutral=False):
        return elo_goals.lambdas(elo[ia], elo[ib], neutral)

    rounds = {k: np.zeros(T) for k in ["r16", "qf", "sf", "final", "winner"]}
    # knockout simulation, vectorised over simulations
    seeds = order  # (n, T)
    po = []  # play-off winners for seeds 9..24 -> pair (9,24) ... (16,17)
    for i in range(8):
        a, b = seeds[:, 8 + i], seeds[:, 23 - i]
        h1, a1 = lam_fn(a, b); h2, a2 = lam_fn(b, a)
        ga_ = rng.poisson(a2) + rng.poisson(h1); gb_ = rng.poisson(a1) + rng.poisson(h2)
        win_a = (ga_ > gb_) | ((ga_ == gb_) & (rng.random(n) < 0.5))
        po.append(np.where(win_a, a, b))
    # 1 v winner(16/17), 2 v winner(15/18), ... listed in bracket order so 1 and 2 can only meet in the final
    r16 = [(seeds[:, i], po[7 - i]) for i in (0, 7, 3, 4, 1, 6, 2, 5)]
    alive = []
    for top, low in r16:
        for t in (top, low):
            np.add.at(rounds["r16"], t, 1)
        h1, a1 = lam_fn(low, top); h2, a2 = lam_fn(top, low)  # higher seed at home in 2nd leg
        g_low = rng.poisson(h1) + rng.poisson(a2); g_top = rng.poisson(a1) + rng.poisson(h2)
        alive.append(np.where((g_top > g_low) | ((g_top == g_low) & (rng.random(n) < 0.5)), top, low))
    for stage in ["qf", "sf", "final"]:
        for t in alive:
            np.add.at(rounds[stage], t, 1)
        nxt = []
        for a, b in zip(alive[::2], alive[1::2]):
            if stage == "final":
                h, aw = lam_fn(a, b, neutral=True)
                ga_, gb_ = rng.poisson(h), rng.poisson(aw)
                nxt.append(np.where((ga_ > gb_) | ((ga_ == gb_) & (rng.random(n) < 0.5)), a, b))
            else:
                h1, a1 = lam_fn(a, b); h2, a2 = lam_fn(b, a)
                ga_ = rng.poisson(h1) + rng.poisson(a2); gb_ = rng.poisson(a1) + rng.poisson(h2)
                nxt.append(np.where((ga_ > gb_) | ((ga_ == gb_) & (rng.random(n) < 0.5)), a, b))
        alive = nxt
    np.add.at(rounds["winner"], alive[0], 1)

    played_pts = np.zeros(T); played = np.zeros(T)
    for r in league[league.result.notna()].itertuples():
        for t, p in ((r.home_club_id, 3 * (r.home_club_goals > r.away_club_goals) + (r.home_club_goals == r.away_club_goals)),
                     (r.away_club_id, 3 * (r.away_club_goals > r.home_club_goals) + (r.home_club_goals == r.away_club_goals))):
            played_pts[idx[t]] += p; played[idx[t]] += 1
    out = pd.DataFrame(dict(
        club_id=teams, club=[names.get(t, str(t)) for t in teams], played=played.astype(int),
        points=played_pts.astype(int), elo=elo.round(0), exp_points=pts.mean(0).round(1),
        top8=(place < 8).mean(0), playoff=((place >= 8) & (place < 24)).mean(0), out=(place >= 24).mean(0),
        reach_r16=rounds["r16"] / n, reach_qf=rounds["qf"] / n, reach_sf=rounds["sf"] / n,
        reach_final=rounds["final"] / n, win=rounds["winner"] / n))
    return out.sort_values(["win", "exp_points"], ascending=False).reset_index(drop=True)
