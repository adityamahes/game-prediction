"""Synthetic football data with the same schema as transfermarkt-datasets.

Used by the tests and by ``--synthetic`` so every script runs offline. The
simulator is simple but has real structure for the models to find:

* each player has a hidden quality that drifts with age;
* team strength comes from the players in the lineup, and goals are Poisson
  draws from attack-vs-defence strength plus home advantage;
* goals and assists go mostly to attackers, weighted by quality;
* market values depend on quality, age and recent output, plus noise.

The latest season is only half played, like a real mid-season snapshot.
Club and player names are invented so results are never mistaken for real ones.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

LEAGUES = {"GB1": ("Premier League", "England"), "ES1": ("LaLiga", "Spain"), "IT1": ("Serie A", "Italy")}
SQUAD_TEMPLATE = (
    ["Goalkeeper"] * 3 + ["Centre-Back"] * 5 + ["Left-Back"] * 2 + ["Right-Back"] * 2
    + ["Defensive Midfield"] * 2 + ["Central Midfield"] * 3 + ["Attacking Midfield"] * 2
    + ["Left Winger"] * 2 + ["Right Winger"] * 2 + ["Centre-Forward"] * 2
)
XI_SLOTS = ["Goalkeeper", "Centre-Back", "Centre-Back", "Left-Back", "Right-Back",
            "Defensive Midfield", "Central Midfield", "Attacking Midfield",
            "Left Winger", "Right Winger", "Centre-Forward"]
BROAD = {"Goalkeeper": "Goalkeeper", "Centre-Back": "Defender", "Left-Back": "Defender",
         "Right-Back": "Defender", "Defensive Midfield": "Midfield", "Central Midfield": "Midfield",
         "Attacking Midfield": "Midfield", "Left Winger": "Attack", "Right Winger": "Attack",
         "Centre-Forward": "Attack"}
GOAL_W = {"Goalkeeper": 0.0, "Centre-Back": 0.25, "Left-Back": 0.2, "Right-Back": 0.2,
          "Defensive Midfield": 0.35, "Central Midfield": 0.7, "Attacking Midfield": 1.5,
          "Left Winger": 1.8, "Right Winger": 1.8, "Centre-Forward": 3.5}
ASSIST_W = {"Goalkeeper": 0.02, "Centre-Back": 0.2, "Left-Back": 0.8, "Right-Back": 0.8,
            "Defensive Midfield": 0.6, "Central Midfield": 1.2, "Attacking Midfield": 2.0,
            "Left Winger": 1.8, "Right Winger": 1.8, "Centre-Forward": 1.1}
DEFENSIVE = {"Goalkeeper", "Centre-Back", "Left-Back", "Right-Back", "Defensive Midfield"}

FIRST = ["Alex", "Ben", "Carlos", "Dani", "Emil", "Felix", "Gabriel", "Hugo", "Ivan", "Jonas",
         "Kai", "Leo", "Marco", "Nico", "Oscar", "Pablo", "Rafael", "Sami", "Theo", "Victor",
         "Will", "Yusuf", "Zane", "Luca", "Mateo", "Enzo", "Joao", "Kofi", "Ryo", "Tomas"]
LAST = ["Abara", "Bellini", "Costa", "Duarte", "Eriksen", "Ferro", "Garnier", "Holm", "Ibe",
        "Jansen", "Kovac", "Lindqvist", "Moreau", "Novak", "Okafor", "Pereira", "Quist", "Rossi",
        "Silva", "Tanaka", "Ueda", "Vidal", "Weller", "Xavier", "Young", "Zielinski", "Marsh",
        "Brandt", "Castell", "Dorsey", "Ekwueme", "Falk", "Grieve", "Hartley", "Ivers"]
TOWN_A = ["North", "South", "East", "West", "Kings", "Queens", "Old", "New", "Port", "Ash",
          "Black", "White", "Red", "Green", "Stone", "Iron", "Silver", "Oak", "Elm", "Bridge"]
TOWN_B = ["bridge", "ford", "ham", "ton", "field", "wick", "mouth", "dale", "port", "chester"]


def _round_robin(n: int) -> list[list[tuple[int, int]]]:
    """Circle-method double round robin: list of rounds of (home, away) index pairs."""
    idx = list(range(n))
    rounds = []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            a, b = idx[i], idx[n - 1 - i]
            pairs.append((a, b) if (r + i) % 2 == 0 else (b, a))
        rounds.append(pairs)
        idx = [idx[0]] + [idx[-1]] + idx[1:-1]
    return rounds + [[(b, a) for a, b in rnd] for rnd in rounds]


SUBS = sorted(set(SQUAD_TEMPLATE))
SUB_IDX = {s: i for i, s in enumerate(SUBS)}
GK = SUB_IDX["Goalkeeper"]
_GOAL_W = np.array([GOAL_W[s] for s in SUBS])
_ASSIST_W = np.array([ASSIST_W[s] for s in SUBS])
_IS_DEF = np.array([s in DEFENSIVE for s in SUBS])
_XI = [SUB_IDX[s] for s in XI_SLOTS]


@lru_cache(maxsize=4)
def make_dataset(seed: int = 7, first_season: int = 2018, n_seasons: int = 8,
                 clubs_per_league: int = 20) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    seasons = list(range(first_season, first_season + n_seasons))

    # ------------------------------------------------------------ clubs
    clubs, names_used = [], set()
    cid = 100
    for comp in LEAGUES:
        offset = {"GB1": 0.15, "ES1": 0.05, "IT1": 0.0}[comp]
        for _ in range(clubs_per_league):
            while True:
                nm = str(rng.choice(TOWN_A)) + str(rng.choice(TOWN_B))
                if nm not in names_used:
                    names_used.add(nm)
                    break
            suffix = "Football Club" if comp == "GB1" else "Club"
            clubs.append(dict(club_id=cid, club_code=nm.lower(), name=f"{nm} {suffix}",
                              domestic_competition_id=comp, base=offset + rng.normal(0, 0.35)))
            cid += 1
    clubs = pd.DataFrame(clubs)
    club_base = clubs.set_index("club_id")["base"].to_dict()
    club_league = clubs.set_index("club_id")["domestic_competition_id"].to_dict()
    club_name = clubs.set_index("club_id")["name"].to_dict()

    # ------------------------------------------------------------ players (column lists)
    pl = {k: [] for k in ["first_name", "last_name", "dob", "sub", "foot", "height", "q", "club", "last_season"]}

    def add_player(sub, club, season, age, q):
        pl["first_name"].append(str(rng.choice(FIRST)))
        pl["last_name"].append(str(rng.choice(LAST)))
        pl["dob"].append(pd.Timestamp(int(season - age), int(rng.integers(1, 13)), int(rng.integers(1, 28))))
        pl["sub"].append(SUB_IDX[sub])
        pl["foot"].append(str(rng.choice(["right", "left", "both"], p=[0.7, 0.25, 0.05])))
        tall = sub in ("Goalkeeper", "Centre-Back")
        pl["height"].append(int(rng.normal(190 if tall else 180, 5)))
        pl["q"].append(q)
        pl["club"].append(club)
        pl["last_season"].append(season)

    for c in clubs.itertuples():
        for sub in SQUAD_TEMPLATE:
            add_player(sub, c.club_id, first_season, int(rng.integers(18, 34)), c.base + rng.normal(0, 0.3))

    games, app_chunks, vals, transfers = [], [], [], []
    game_id = 1

    for si, season in enumerate(seasons):
        partial = si == len(seasons) - 1
        start = pd.Timestamp(season, 8, 10)
        if si > 0:
            birth_year = np.array([d.year for d in pl["dob"]])
            age = season - birth_year
            q = np.array(pl["q"])
            last = np.array(pl["last_season"])
            active = last == season - 1
            growth = np.where(age < 24, 0.08, np.where(age > 30, -0.09, 0.0))
            q = q + np.where(active, growth + rng.normal(0, 0.08, len(q)), 0)
            pl["q"] = list(q)
            retiring = np.where(active & (age >= 35))[0]
            stay = np.where(active & (age < 35))[0]
            for i in stay:
                pl["last_season"][i] = season
            for i in retiring:  # replaced by an academy player in the same slot
                club = pl["club"][i]
                add_player(SUBS[pl["sub"][i]], club, season, int(rng.integers(17, 21)),
                           club_base[club] - 0.3 + rng.normal(0, 0.3))
            # transfers: swap two players of the same position between clubs
            sub_arr = np.array(pl["sub"])
            act = np.array(pl["last_season"]) == season
            for i in np.where(act & (rng.random(len(act)) < 0.06))[0]:
                club_arr = np.array(pl["club"])
                same = np.where(act & (sub_arr == sub_arr[i]) & (club_arr != club_arr[i]))[0]
                if len(same):
                    o = int(rng.choice(same))
                    for a, b in ((i, o), (o, i)):
                        transfers.append((a + 10000, pd.Timestamp(season, 7, 1), f"{season % 100:02d}/{(season + 1) % 100:02d}",
                                          pl["club"][a], pl["club"][b]))
                    pl["club"][i], pl["club"][o] = pl["club"][o], pl["club"][i]

        Q = np.array(pl["q"]); SUB = np.array(pl["sub"]); CLUB = np.array(pl["club"])
        ACTIVE = np.array(pl["last_season"]) == season
        N = len(Q)
        s_min = np.zeros(N); s_goals = np.zeros(N); s_ast = np.zeros(N)

        for comp in LEAGUES:
            ids = clubs.loc[clubs["domestic_competition_id"] == comp, "club_id"].tolist()
            order = rng.permutation(len(ids))
            schedule = _round_robin(len(ids))
            n_rounds = len(schedule) // 2 - 2 if partial else len(schedule)
            squads = {}
            for c in ids:
                idx = np.where(ACTIVE & (CLUB == c))[0]
                squads[c] = (idx, SUB[idx], Q[idx])
            for rnd in range(n_rounds):
                date = start + pd.Timedelta(days=7 * rnd + (14 if rnd > 18 else 0))
                for a, b in schedule[rnd]:
                    h, w = ids[order[a]], ids[order[b]]
                    lineup = {}
                    for club in (h, w):
                        idx, sub, q = squads[club]
                        n = len(idx)
                        avail = rng.random(n) > 0.1
                        noisy = q + rng.normal(0, 0.15, n)
                        used = np.zeros(n, bool)
                        xi = []
                        for slot in _XI:
                            cand = avail & ~used & (sub == slot)
                            if not cand.any():
                                cand = ~used & (sub != GK) if slot != GK else ~used & (sub == GK)
                            j = int(np.argmax(np.where(cand, noisy, -np.inf)))
                            used[j] = True
                            xi.append(j)
                        mins = np.zeros(n)
                        mins[xi] = 90
                        bench = np.where(~used & (sub != GK))[0]
                        for j in rng.choice(bench, size=min(3, len(bench)), replace=False):
                            off = xi[int(rng.integers(1, 11))]
                            m = int(rng.integers(10, 35))
                            if mins[off] > m + 30:
                                mins[off] -= m
                                mins[j] = m
                        lineup[club] = mins

                    def strength(club, defensive):
                        idx, sub, q = squads[club]
                        m = (lineup[club] >= 45) & (_IS_DEF[sub] == defensive)
                        return q[m].mean()

                    lam_h = np.exp(0.34 + 0.13 + 0.85 * (strength(h, False) - strength(w, True)))
                    lam_a = np.exp(0.34 - 0.13 + 0.85 * (strength(w, False) - strength(h, True)))
                    gh, ga = int(rng.poisson(lam_h)), int(rng.poisson(lam_a))
                    games.append((game_id, comp, season, f"{rnd + 1}. Matchday", date, h, w, gh, ga,
                                  club_name[h], club_name[w], "domestic_league"))
                    for club, n_goals in ((h, gh), (w, ga)):
                        idx, sub, q = squads[club]
                        mins = lineup[club]
                        on = np.where(mins > 0)[0]
                        gw = _GOAL_W[sub[on]] * np.exp(q[on]) * mins[on]
                        aw = _ASSIST_W[sub[on]] * np.exp(q[on]) * mins[on]
                        goals = np.zeros(len(on), int)
                        assists = np.zeros(len(on), int)
                        for _ in range(n_goals):
                            s = rng.choice(len(on), p=gw / gw.sum())
                            goals[s] += 1
                            if rng.random() < 0.75:
                                w2 = aw.copy(); w2[s] = 0
                                assists[rng.choice(len(on), p=w2 / w2.sum())] += 1
                        yc = (rng.random(len(on)) < np.where(_IS_DEF[sub[on]], 0.12, 0.07)).astype(int)
                        rc = (rng.random(len(on)) < 0.004).astype(int)
                        pids = idx[on]
                        app_chunks.append(pd.DataFrame(dict(
                            game_id=game_id, player_id=pids + 10000, player_club_id=club, date=date,
                            competition_id=comp, yellow_cards=yc, red_cards=rc, goals=goals,
                            assists=assists, minutes_played=mins[on].astype(int))))
                        s_min[pids] += mins[on]; s_goals[pids] += goals; s_ast[pids] += assists
                    game_id += 1

        # ---------------------------------------------------------- Champions League
        def club_strength(club):
            idx = np.where(ACTIVE & (CLUB == club))[0]
            sub, q = SUB[idx], Q[idx]
            best = np.concatenate([np.sort(q[sub == slot])[::-1][: _XI.count(slot)] for slot in set(_XI)])
            bsub = np.concatenate([[slot] * min(_XI.count(slot), (sub == slot).sum()) for slot in set(_XI)])
            return best[~_IS_DEF[bsub]].mean(), best[_IS_DEF[bsub]].mean()

        ranked = {comp: sorted(clubs.loc[clubs.domestic_competition_id == comp, "club_id"],
                               key=lambda c: -np.mean(Q[ACTIVE & (CLUB == c)])) for comp in LEAGUES}
        entrants = ranked["GB1"][:11] + ranked["ES1"][:11] + ranked["IT1"][:10]
        strength = {c: club_strength(c) for c in entrants}
        cl_rounds_played = 4 if partial else 99

        def cl_game(h, w, rnd_label, date, neutral=False, played=True):
            nonlocal game_id
            ha = 0.0 if neutral else 0.13
            lam_h = np.exp(0.34 + ha + 0.85 * (strength[h][0] - strength[w][1]))
            lam_a = np.exp(0.34 - ha + 0.85 * (strength[w][0] - strength[h][1]))
            gh, ga = (int(rng.poisson(lam_h)), int(rng.poisson(lam_a))) if played else (np.nan, np.nan)
            games.append((game_id, "CL", season, rnd_label, date, h, w, gh, ga, club_name[h], club_name[w],
                          "international_cup"))
            game_id += 1
            return gh, ga

        order_cl = rng.permutation(entrants)
        groups = [list(order_cl[i * 4:(i + 1) * 4]) for i in range(8)]
        md_dates = [start + pd.Timedelta(days=7 * r + 3) for r in (5, 7, 10, 12, 15, 17)]
        rr = _round_robin(4)
        table = {c: [0, 0] for c in entrants}  # points, goal difference
        for gi, grp in enumerate(groups):
            for md, pairs in enumerate(rr):
                for a, b in pairs:
                    h, w = grp[a], grp[b]
                    gh, ga = cl_game(h, w, f"Group {'ABCDEFGH'[gi]}", md_dates[md], played=md < cl_rounds_played)
                    if md < cl_rounds_played:
                        table[h][0] += 3 * (gh > ga) + (gh == ga); table[w][0] += 3 * (ga > gh) + (gh == ga)
                        table[h][1] += gh - ga; table[w][1] += ga - gh
        if not partial:
            ranked_groups = [sorted(g, key=lambda c: (-table[c][0], -table[c][1], rng.random())) for g in groups]
            winners = [g[0] for g in ranked_groups]
            runners = list(rng.permutation([g[1] for g in ranked_groups]))
            ties = list(zip(runners, winners))
            ko_dates = {"last 16": (26, 29), "Quarter-Finals": (32, 33), "Semi-Finals": (35, 36)}
            for stage, (r1, r2) in ko_dates.items():
                nxt = []
                for a, b in ties:
                    g1 = cl_game(a, b, f"{stage} 1st leg", start + pd.Timedelta(days=7 * r1 + 3))
                    g2 = cl_game(b, a, f"{stage} 2nd leg", start + pd.Timedelta(days=7 * r2 + 3))
                    agg_a, agg_b = g1[0] + g2[1], g1[1] + g2[0]
                    nxt.append(a if agg_a > agg_b or (agg_a == agg_b and rng.random() < 0.5) else b)
                nxt = list(rng.permutation(nxt))
                ties = list(zip(nxt[::2], nxt[1::2]))
            (a, b), = ties
            cl_game(a, b, "Final", start + pd.Timedelta(days=7 * 38 + 6), neutral=True)

        # market valuations: mid-season, plus end of season when the season is complete
        dates = [pd.Timestamp(season, 12, 15)] + ([] if partial else [pd.Timestamp(season + 1, 6, 1)])
        cur = np.where(ACTIVE)[0]
        dob = pd.to_datetime(pd.Series([pl["dob"][i] for i in cur]))
        pos_mult = np.array([{"Goalkeeper": 0.6, "Defender": 0.85, "Midfield": 1.0, "Attack": 1.1}[BROAD[SUBS[s]]]
                             for s in SUB[cur]])
        for d in dates:
            age = ((d - dob).dt.days / 365.25).values
            ga90 = (s_goals[cur] + s_ast[cur]) / np.maximum(s_min[cur], 450) * 90
            share = s_min[cur] / (90 * (19 if (partial or d.month == 12) else 38))
            log_v = (15.6 + 1.5 * Q[cur] + 0.9 * np.clip(share, 0, 1) + 0.7 * ga90
                     - 0.012 * (age - 24) ** 2 + np.log(pos_mult) + rng.normal(0, 0.25, len(cur)))
            v = np.maximum(np.round(np.exp(log_v) / 50_000) * 50_000, 100_000).astype(int)
            vals.append(pd.DataFrame(dict(player_id=cur + 10000, date=d, market_value_in_eur=v,
                                          current_club_id=CLUB[cur])))

    last_season = seasons[-1]
    games = pd.DataFrame(games, columns=["game_id", "competition_id", "season", "round", "date", "home_club_id",
                                         "away_club_id", "home_club_goals", "away_club_goals", "home_club_name",
                                         "away_club_name", "competition_type"])
    appearances = pd.concat(app_chunks, ignore_index=True)
    appearances.insert(0, "appearance_id", np.arange(1, len(appearances) + 1))
    valuations = pd.concat(vals, ignore_index=True)
    valuations["player_club_domestic_competition_id"] = valuations["current_club_id"].map(club_league)

    P = pd.DataFrame(dict(
        player_id=np.arange(len(pl["q"])) + 10000, first_name=pl["first_name"], last_name=pl["last_name"],
        date_of_birth=pd.to_datetime(pd.Series(pl["dob"])), sub_position=[SUBS[s] for s in pl["sub"]],
        foot=pl["foot"], height_in_cm=pl["height"], current_club_id=pl["club"], last_season=pl["last_season"]))
    P["position"] = P["sub_position"].map(BROAD)
    P["name"] = P["first_name"] + " " + P["last_name"]
    P["current_club_name"] = P["current_club_id"].map(club_name)
    P["current_club_domestic_competition_id"] = P["current_club_id"].map(club_league)
    last_val = valuations.sort_values("date").groupby("player_id")["market_value_in_eur"]
    P["market_value_in_eur"] = P["player_id"].map(last_val.last())
    P["highest_market_value_in_eur"] = P["player_id"].map(last_val.max())
    P["contract_expiration_date"] = pd.to_datetime(
        pd.Series((last_season + 1 + rng.integers(0, 5, len(P))).astype(str)) + "-06-30")
    P["country_of_citizenship"] = rng.choice(["England", "Spain", "Italy", "France", "Brazil", "Nigeria"], len(P))

    appearances["player_name"] = appearances["player_id"].map(P.set_index("player_id")["name"])
    appearances["player_current_club_id"] = appearances["player_id"].map(P.set_index("player_id")["current_club_id"])

    clubs_out = clubs.drop(columns=["base"]).assign(last_season=last_season, squad_size=len(SQUAD_TEMPLATE))
    competitions = pd.DataFrame([dict(competition_id=k, name=v[0], type="domestic_league",
                                      sub_type="first_tier", country_name=v[1]) for k, v in LEAGUES.items()]
                                + [dict(competition_id="CL", name="uefa-champions-league", type="international_cup",
                                        sub_type="uefa_champions_league", country_name=None)])
    tr = pd.DataFrame(transfers, columns=["player_id", "transfer_date", "transfer_season", "from_club_id", "to_club_id"])
    tr["from_club_name"] = tr.from_club_id.map(club_name)
    tr["to_club_name"] = tr.to_club_id.map(club_name)
    tr["market_value_in_eur"] = np.nan
    tr["transfer_fee"] = np.nan
    tr["player_name"] = tr.player_id.map(P.set_index("player_id")["name"])
    return dict(competitions=competitions, clubs=clubs_out, games=games, players=P,
                appearances=appearances, player_valuations=valuations, transfers=tr)
