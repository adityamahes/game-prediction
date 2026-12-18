"""Champions League match features, built in one chronological pass over every
club game in every competition (domestic leagues, cups, all European games).

Why every competition: Champions League sides meet rarely, so their strength
has to come from their whole season. One global Elo rating ties the leagues
together through European games: if Spanish sides keep beating Dutch sides,
every Spanish rating rises relative to every Dutch one.

Each feature uses only games played *before* kickoff.

  strength     global Elo (home, away, difference, expected score)
  pi-ratings   Constantinou & Fenton (2013): separate home and away ratings per club, learned
               from goal-difference errors (the rating behind the 2017 Soccer Prediction
               Challenge winner); pi_gd is the expected goal difference
  league       average Elo of each club's domestic league (how tough its week-in week-out games are)
  form         Elo-adjusted form: average of (actual - expected) over the last
               10 games, so beating weak teams doesn't count as good form
  attack/def   goals for and against per game over the last 10 games
  squad        market value of recent lineups (Transfermarkt appearances)
  experience   Champions League games and points per game in the last 3 seasons
  fatigue      days since the previous game in any competition
  stage        knockout?, second leg?, first-leg goal difference, neutral venue (final)
  team sheet   points per game over the last 5, clean-sheet rate, the home side's record at home and
               the away side's away (last 10 each), domestic league points per game and table position
  h2h          meetings in the last 8 years: how many, points per game and goal difference for the home side
  lineup       the XI that starts: its market value, how it compares with the club's usual XI, and how
               many of the club's regulars (most-used 11 over the last 10 games) are missing from it,
               which is how injuries, suspensions and rotation show up
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from common.data import TOP5_LEAGUES, load
from ucl.config import EUROPEAN, UCL

DEFAULT_ELO = dict(k=20.0, k_euro=1.25, k_cup=0.6, home_adv=55.0, regress=0.2, new_offset=-120.0,
                   unknown_start=1350.0, pi_lambda=0.06, pi_gamma=0.5)


def _pi_expected(r: float) -> float:
    """Pi-rating -> expected goal difference (b=10, c=3 as in Constantinou & Fenton 2013)."""
    return (10 ** (abs(r) / 3) - 1) * (1 if r >= 0 else -1)
KNOCKOUT_WORDS = ("last 16", "quarter", "semi", "final", "intermediate", "round of 16", "play-off", "playoff",
                  "knockout", "leg", "qualifying")
QUALIFIERS = {"CLQ", "ELQ", "ECLQ"}

SIDE = ["elo", "league_elo", "form_resid", "gf10", "ga10", "rest_days", "squad_value", "cl_games_3y", "cl_ppg_3y",
        "ppg5", "cs10", "dom_ppg", "dom_rank", "xi_value", "xi_vs_usual", "regulars_missing"]
FEATURES = ([f"home_{f}" for f in SIDE] + [f"away_{f}" for f in SIDE]
            + ["elo_diff", "elo_expect", "squad_value_diff", "form_diff", "neutral", "is_knockout", "is_second_leg",
               "first_leg_gd", "is_ucl", "comp_tier", "home_pi_home", "away_pi_away", "home_pi_away", "away_pi_home",
               "pi_gd", "home_venue_ppg", "away_venue_ppg", "h2h_n", "h2h_ppg", "h2h_gd", "xi_value_diff"])
FEATURE_GROUPS = {
    "elo": ["home_elo", "away_elo", "elo_diff", "elo_expect"],
    "form": ["home_form_resid", "away_form_resid", "form_diff", "home_gf10", "home_ga10", "away_gf10", "away_ga10"],
    "squad_value": ["home_squad_value", "away_squad_value", "squad_value_diff"],
    "experience": ["home_cl_games_3y", "away_cl_games_3y", "home_cl_ppg_3y", "away_cl_ppg_3y"],
    "fatigue": ["home_rest_days", "away_rest_days"],
    "league": ["home_league_elo", "away_league_elo"],
    "pi": ["home_pi_home", "away_pi_away", "home_pi_away", "away_pi_home", "pi_gd"],
    "stage": ["neutral", "is_knockout", "is_second_leg", "first_leg_gd"],
    "team_sheet": ["home_ppg5", "away_ppg5", "home_cs10", "away_cs10", "home_venue_ppg", "away_venue_ppg",
                   "home_dom_ppg", "away_dom_ppg", "home_dom_rank", "away_dom_rank"],
    "h2h": ["h2h_n", "h2h_ppg", "h2h_gd"],
    "lineup": ["home_xi_value", "away_xi_value", "xi_value_diff", "home_xi_vs_usual", "away_xi_vs_usual",
               "home_regulars_missing", "away_regulars_missing"],
}
# asked for explicitly: kept in every model even when the ablation says a group adds nothing
REQUIRED_GROUPS = {"form", "league", "team_sheet", "h2h", "lineup"}
COMP_TIER = {"CL": 2, "EL": 1, "UCOL": 0, "CLQ": 0.5, "ELQ": -0.5, "ECLQ": -1, "USC": 2}


def _domestic_league_ids(synthetic) -> set[str]:
    comps = load("competitions", synthetic)
    return set(comps.loc[comps["type"] == "domestic_league", "competition_id"])


def _skip_ids(synthetic) -> set[str]:
    comps = load("competitions", synthetic)
    return set(comps.loc[comps["type"] == "national_team_competition", "competition_id"])


def is_knockout(rnd: str, comp: str) -> bool:
    r = str(rnd).lower()
    return comp in QUALIFIERS or (any(w in r for w in KNOCKOUT_WORDS) and "group" not in r)


def run(games: pd.DataFrame, params: dict | None = None, synthetic: bool | None = None,
        feature_comps: set[str] | None = None, collect: bool = True):
    """Walk through all games in date order. Returns (feature rows for ``feature_comps`` games, final ratings).

    With ``collect=False`` it only returns the Elo Brier score on European games (used for tuning)."""
    p = {**DEFAULT_ELO, **(params or {})}
    feature_comps = set(EUROPEAN) if feature_comps is None else feature_comps
    domestic = _domestic_league_ids(synthetic)
    skip = _skip_ids(synthetic)
    g = games[~games.competition_id.isin(skip)].sort_values(["date", "game_id"])

    rating: dict[int, float] = {}
    pi_h: dict[int, float] = defaultdict(float)  # pi-rating when playing at home
    pi_a: dict[int, float] = defaultdict(float)  # ... and away
    league_of: dict[int, str] = {}
    hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=10))  # (resid, gf, ga)
    last_date: dict[int, pd.Timestamp] = {}
    cl_record: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0, 0.0])  # (club, season) -> games, points
    ko_meetings: dict[tuple, tuple] = {}
    pts5: dict[int, deque] = defaultdict(lambda: deque(maxlen=5))
    venue = {"home": defaultdict(lambda: deque(maxlen=10)), "away": defaultdict(lambda: deque(maxlen=10))}
    meetings: dict[frozenset, deque] = defaultdict(lambda: deque(maxlen=6))  # (date, home, gh, ga)
    dom: dict[tuple, list] = defaultdict(lambda: [0, 0, 0])  # (club, football year) -> games, points, gd
    dom_clubs: dict[tuple, set] = defaultdict(set)  # (league, football year) -> clubs
    rows, brier, n_brier = [], 0.0, 0
    current_season = None
    warm = [False]  # promoted-club offset only applies after the first year of data
    league_cache = [None, {}]
    first_date = g.date.min()

    def league_mean(lg, min_clubs=1):
        vals = [rating[c] for c, l in league_of.items() if l == lg and c in rating]
        return float(np.mean(vals)) if len(vals) >= min_clubs else None

    def start_rating(club, comp):
        if comp in domestic:  # newly promoted clubs start below their league's average
            m = league_mean(comp, min_clubs=8) if warm[0] else None
            return (m + p["new_offset"]) if m is not None else (1500.0 if comp in TOP5_LEAGUES else 1400.0)
        return p["unknown_start"]  # first seen in a European game: usually a club from a small league

    cols = ["game_id", "competition_id", "season", "round", "date", "home_club_id", "away_club_id",
            "home_club_goals", "away_club_goals", "status", "neutral"]
    for gid, comp, season, rnd, date, h, a, gh, ga, status, neutral in g[cols].itertuples(index=False, name=None):
        warm[0] = warm[0] or (date - first_date).days > 365
        football_year = date.year if date.month >= 7 else date.year - 1
        if football_year != current_season:  # each summer, pull ratings part-way back to their league average
            if current_season is not None and football_year > current_season:
                means = {lg: league_mean(lg) for lg in set(league_of.values())}
                for c in rating:
                    m = means.get(league_of.get(c)) if league_of.get(c) else None
                    if m is not None:
                        rating[c] = m + (rating[c] - m) * (1 - p["regress"])
            current_season = football_year
        played = status == "post" and gh == gh and ga == ga
        if not played and comp not in feature_comps:
            continue
        for c in (h, a):
            if c not in rating:
                rating[c] = start_rating(c, comp)
            if comp in domestic:
                league_of[c] = comp
        rh, ra = rating[h], rating[a]
        hfa = 0.0 if neutral else p["home_adv"]
        exp_h = 1 / (1 + 10 ** ((ra - rh - hfa) / 400))

        if collect and comp in feature_comps:
            if league_cache[0] != date:  # league averages, recomputed once per match day
                sums = defaultdict(lambda: [0.0, 0])
                for c, lg in league_of.items():
                    sums[lg][0] += rating[c]; sums[lg][1] += 1
                league_cache[:] = [date, {lg: t / n for lg, (t, n) in sums.items() if n >= 8}]
            ko = is_knockout(rnd, comp)
            pair = (comp, season, frozenset((h, a)))
            first = ko_meetings.get(pair) if ko else None
            second = first is not None and (date - first[0]).days <= 70
            row = dict(game_id=gid, competition_id=comp, season=season, round=rnd, date=date, home_club_id=h,
                       away_club_id=a, home_club_goals=gh, away_club_goals=ga, status=status,
                       neutral=float(bool(neutral)), elo_diff=rh - ra, elo_expect=exp_h,
                       is_knockout=float(ko), is_second_leg=float(second),
                       first_leg_gd=(first[1].get(h, 0) - first[1].get(a, 0)) if second else 0.0,
                       is_ucl=float(comp == UCL), comp_tier=COMP_TIER.get(comp, 0))
            for side, c in (("home", h), ("away", a)):
                hh = hist[c]
                row[f"{side}_elo"] = rating[c]
                row[f"{side}_league_elo"] = league_cache[1].get(league_of.get(c), np.nan)
                row[f"{side}_form_resid"] = np.mean([x[0] for x in hh]) if hh else np.nan
                row[f"{side}_gf10"] = np.mean([x[1] for x in hh]) if hh else np.nan
                row[f"{side}_ga10"] = np.mean([x[2] for x in hh]) if hh else np.nan
                row[f"{side}_rest_days"] = min((date - last_date[c]).days, 21) if c in last_date else np.nan
                p5 = pts5[c]
                row[f"{side}_ppg5"] = np.mean(p5) if len(p5) >= 3 else np.nan
                row[f"{side}_cs10"] = np.mean([x[2] == 0 for x in hh]) if len(hh) >= 5 else np.nan
                lg, rec = league_of.get(c), dom[(c, football_year)]
                if lg and rec[0] >= 3:
                    row[f"{side}_dom_ppg"] = rec[1] / rec[0]
                    others = [(dom[(o, football_year)][1] / dom[(o, football_year)][0], dom[(o, football_year)][2])
                              for o in dom_clubs[(lg, football_year)] if o != c and dom[(o, football_year)][0] >= 3]
                    me = (rec[1] / rec[0], rec[2])
                    row[f"{side}_dom_rank"] = (sum(me > o for o in others) / len(others)) if others else np.nan
                else:
                    row[f"{side}_dom_ppg"] = row[f"{side}_dom_rank"] = np.nan
                recs = [cl_record[(c, s)] for s in (season - 1, season - 2, season - 3)]
                n = sum(r[0] for r in recs)
                row[f"{side}_cl_games_3y"] = n
                row[f"{side}_cl_ppg_3y"] = sum(r[1] for r in recs) / n if n else np.nan
            row["form_diff"] = row["home_form_resid"] - row["away_form_resid"]
            vh, va = venue["home"][h], venue["away"][a]
            row["home_venue_ppg"] = np.mean(vh) if len(vh) >= 3 and not neutral else np.nan
            row["away_venue_ppg"] = np.mean(va) if len(va) >= 3 and not neutral else np.nan
            mt = [m for m in meetings[frozenset((h, a))] if (date - m[0]).days <= 8 * 365]
            row["h2h_n"] = len(mt)
            if mt:
                gds = [(m[2] - m[3]) if m[1] == h else (m[3] - m[2]) for m in mt]
                row["h2h_ppg"] = np.mean([3 * (x > 0) + (x == 0) for x in gds])
                row["h2h_gd"] = float(np.mean(gds))
            else:
                row["h2h_ppg"] = row["h2h_gd"] = np.nan
            row.update(home_pi_home=pi_h[h], away_pi_away=pi_a[a], home_pi_away=pi_a[h], away_pi_home=pi_h[a])
            if neutral:  # no home side: use each club's average of its home and away ratings
                row["pi_gd"] = _pi_expected((pi_h[h] + pi_a[h]) / 2) - _pi_expected((pi_h[a] + pi_a[a]) / 2)
            else:
                row["pi_gd"] = _pi_expected(pi_h[h]) - _pi_expected(pi_a[a])
            rows.append(row)

        if not played:
            continue
        actual = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        if comp in EUROPEAN and not collect:
            brier += (actual - exp_h) ** 2
            n_brier += 1
        gd = abs(gh - ga)
        mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
        k = p["k"] * (p["k_euro"] if comp in EUROPEAN else 1.0 if comp in domestic else p["k_cup"])
        delta = k * mult * (actual - exp_h)
        rating[h], rating[a] = rh + delta, ra - delta
        # pi-rating update: error between observed and expected goal difference, dampened by log
        exp_gd = _pi_expected(pi_h[h]) - _pi_expected(pi_a[a])
        err = (gh - ga) - exp_gd
        psi = 3 * np.log10(1 + abs(err)) * (1 if err > 0 else -1)
        lam, gam = p["pi_lambda"], p["pi_gamma"]
        old_hh, old_aa = pi_h[h], pi_a[a]
        pi_h[h] += psi * lam
        pi_a[h] += (pi_h[h] - old_hh) * gam
        pi_a[a] -= psi * lam
        pi_h[a] += (pi_a[a] - old_aa) * gam
        hist[h].append((actual - exp_h, gh, ga))
        hist[a].append(((1 - actual) - (1 - exp_h), ga, gh))
        last_date[h] = last_date[a] = date
        ph, pa = 3 * (gh > ga) + (gh == ga), 3 * (ga > gh) + (gh == ga)
        pts5[h].append(ph); pts5[a].append(pa)
        if not neutral:
            venue["home"][h].append(ph); venue["away"][a].append(pa)
        meetings[frozenset((h, a))].append((date, h, gh, ga))
        if comp in domestic:
            for c, pts, d in ((h, ph, gh - ga), (a, pa, ga - gh)):
                r = dom[(c, football_year)]
                r[0] += 1; r[1] += pts; r[2] += d
                dom_clubs[(comp, football_year)].add(c)
        if comp == UCL:
            for c, pts in ((h, 3 * (gh > ga) + (gh == ga)), (a, 3 * (ga > gh) + (gh == ga))):
                cl_record[(c, season)][0] += 1
                cl_record[(c, season)][1] += pts
        if is_knockout(rnd, comp):
            pair = (comp, season, frozenset((h, a)))
            if pair not in ko_meetings:
                ko_meetings[pair] = (date, {h: gh, a: ga})

    if not collect:
        return brier / max(n_brier, 1)
    feats = pd.DataFrame(rows)
    ratings = pd.DataFrame(dict(club_id=list(rating), elo=list(rating.values()),
                                league=[league_of.get(c) for c in rating],
                                last_game=[last_date.get(c) for c in rating]))
    return feats, ratings


def squad_values(club_ids: set[int], synthetic: bool | None = None) -> pd.DataFrame:
    """Per club and game date: rolling mean log market value of the last 5 lineups."""
    try:
        apps = load("appearances", synthetic)[["game_id", "player_id", "player_club_id", "date"]]
        vals = load("player_valuations", synthetic)[["player_id", "date", "market_value_in_eur"]]
    except Exception as exc:
        print(f"  (squad value skipped: {exc})")
        return pd.DataFrame(columns=["club_id", "date", "squad_value"])
    apps = apps[apps.player_club_id.isin(club_ids)].dropna(subset=["date"]).sort_values("date")
    vals = vals.dropna().sort_values("date")
    m = pd.merge_asof(apps, vals, on="date", by="player_id", direction="backward")
    lv = (m.groupby(["player_club_id", "game_id", "date"]).market_value_in_eur.sum(min_count=5).reset_index()
          .rename(columns={"player_club_id": "club_id"}).sort_values(["club_id", "date"]))
    lv["log_v"] = np.log1p(lv.market_value_in_eur)
    lv["squad_value"] = lv.groupby("club_id").log_v.transform(lambda s: s.rolling(5, min_periods=1).mean())
    return lv[["club_id", "date", "squad_value"]].dropna()


def xi_stats(entries: list[tuple]) -> list[dict]:
    """entries: (key, date, players, values) for one club in date order, where players is the XI (ids or
    names) and values their market values. Returns per entry: XI value, value against the usual XI
    (mean of the previous 5) and how many regulars (the 11 most used over the previous 10) are missing."""
    out, past = [], deque(maxlen=10)
    for key, date, players, values in entries:
        known = [v for v in values if v and v == v]
        xi_value = np.log1p(np.sum(known) * 11 / len(known)) if len(known) >= 8 else np.nan
        prev = [x for x in list(past)[-5:] if x[1] == x[1]]
        usual = np.mean([x[1] for x in prev]) if len(prev) >= 3 else np.nan
        missing = np.nan
        if len(past) >= 5:
            counts = defaultdict(int)
            for xi, _ in past:
                for pl in xi:
                    counts[pl] += 1
            regulars = sorted(counts, key=lambda pl: -counts[pl])[:11]
            missing = float(sum(pl not in set(players) for pl in regulars))
        out.append(dict(key=key, date=date, xi_value=xi_value, xi_vs_usual=xi_value - usual, regulars_missing=missing))
        past.append((list(players), xi_value))
    return out


def lineup_features(club_ids: set[int], synthetic: bool | None = None) -> pd.DataFrame:
    """Per club and game (Transfermarkt era): the XI is the 11 players with the most minutes."""
    try:
        apps = load("appearances", synthetic)[["game_id", "player_id", "player_club_id", "date", "minutes_played"]]
        vals = load("player_valuations", synthetic)[["player_id", "date", "market_value_in_eur"]]
    except Exception as exc:
        print(f"  (line-up features skipped: {exc})")
        return pd.DataFrame(columns=["club_id", "game_id", "xi_value", "xi_vs_usual", "regulars_missing"])
    apps = apps[apps.player_club_id.isin(club_ids)].dropna(subset=["date"]).sort_values("date")
    m = pd.merge_asof(apps, vals.dropna().sort_values("date"), on="date", by="player_id", direction="backward")
    m = m.sort_values(["player_club_id", "date", "game_id", "minutes_played"], ascending=[True, True, True, False])
    m = m[m.groupby(["player_club_id", "game_id"]).cumcount() < 11]
    out = []
    for club, g in m.groupby("player_club_id", sort=False):
        entries = [(gid, d, list(x.player_id), list(x.market_value_in_eur))
                   for (gid, d), x in g.groupby(["game_id", "date"], sort=False)]
        entries.sort(key=lambda e: e[1])
        for r in xi_stats(entries):
            out.append(dict(club_id=club, game_id=r["key"], xi_value=r["xi_value"], xi_vs_usual=r["xi_vs_usual"],
                            regulars_missing=r["regulars_missing"]))
    return pd.DataFrame(out)


def espn_lineup_features() -> pd.DataFrame:
    """Live-feed games (game_id = -ESPN event id): XIs kept in state/lineups.json, plus each upcoming
    game's confirmed XI or, before it is out, the club's last XI without its injured players."""
    try:
        from ucl.lineups import projected_xis
        return projected_xis()
    except Exception as exc:
        print(f"  (live line-up features skipped: {exc!r})")
        return pd.DataFrame(columns=["game_id", "side", "xi_value", "xi_vs_usual", "regulars_missing"])


def build(games: pd.DataFrame, params: dict | None = None, synthetic: bool | None = None,
          feature_comps: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    feats, ratings = run(games, params, synthetic, feature_comps)
    if not len(feats):
        return feats, ratings
    clubs = set(feats.home_club_id) | set(feats.away_club_id)
    sv = squad_values(clubs, synthetic).sort_values("date")
    feats = feats.sort_values("date").reset_index(drop=True)
    for side in ("home", "away"):
        right = sv.rename(columns={"club_id": f"{side}_club_id", "squad_value": f"{side}_squad_value"})
        feats = pd.merge_asof(feats, right, on="date", by=f"{side}_club_id", direction="backward",
                              allow_exact_matches=False)
    feats["squad_value_diff"] = feats.home_squad_value - feats.away_squad_value
    lf = lineup_features(clubs, synthetic)
    for side in ("home", "away"):
        r = lf.rename(columns={"club_id": f"{side}_club_id", **{c: f"{side}_{c}" for c in
                                                                ("xi_value", "xi_vs_usual", "regulars_missing")}})
        feats = feats.merge(r, on=["game_id", f"{side}_club_id"], how="left")
    if not synthetic:
        ef = espn_lineup_features()
        for side in ("home", "away") if {"side", "game_id"} <= set(ef.columns) else ():
            e = ef[ef.side == side].drop(columns="side").set_index("game_id")
            for c in ("xi_value", "xi_vs_usual", "regulars_missing"):
                col = f"{side}_{c}"
                fill = feats.game_id.map(e[c]) if len(e) else np.nan
                feats[col] = feats[col].where(feats[col].notna(), fill)
    feats["xi_value_diff"] = feats.home_xi_value - feats.away_xi_value
    played = (feats.status == "post") & feats.home_club_goals.notna()
    feats["result"] = np.where(feats.home_club_goals > feats.away_club_goals, 0,
                               np.where(feats.home_club_goals == feats.away_club_goals, 1, 2)).astype(float)
    feats.loc[~played, "result"] = np.nan
    return feats, ratings
