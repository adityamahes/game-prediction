"""Match ESPN teams to Transfermarkt club ids.

1. Results vote: games in the overlap period (both sources have them) are
   matched on date and score; each match is a vote for "ESPN team X is
   Transfermarkt club Y". This is close to certain for any club that played
   in a covered competition this spring.
2. Names: remaining teams (e.g. newly promoted clubs) are matched by
   normalised name, preferring clubs from the same league.
3. Anything still unmatched becomes a new club (id = 50,000,000 + ESPN id)
   and simply starts with no history.
Manual fixes go in ``ucl/team_aliases.csv`` (espn_id,club_id).
The mapping is saved in ``state/team_map.csv`` and kept stable between runs.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache

import pandas as pd

from ucl.config import NEW_CLUB_OFFSET, TEAM_ALIASES, TEAM_MAP

STOP = {"fc", "cf", "sc", "ac", "afc", "ssc", "sv", "fk", "sk", "nk", "kv", "as", "ss", "us", "ca", "cd", "ud",
        "rc", "rcd", "sd", "sad", "spa", "club", "de", "del", "la", "le", "les", "calcio", "football", "futbol",
        "futebol", "clube", "the", "and", "of", "1", "bk", "if", "ik", "jk", "pfc", "fsv", "vfl", "vfb", "tsg",
        "bv", "sl", "gnk", "hnk", "ofk", "spor", "kulubu", "kulübü", "jsc", "aś", "s", "a", "d"}
REPLACE = {"internazionale": "inter", "kobenhavn": "copenhagen", "agf": "aarhus", "debreceni": "debrecen", "munich": "munchen", "munchen": "munchen", "milano": "milan",
           "turin": "torino", "lisbon": "lisboa", "prague": "praha", "praag": "praha", "bodoglimt": "bodo glimt",
           "saint": "st", "st.": "st", "psg": "paris st germain", "atletico": "atletico", "atlético": "atletico",
           "athletic": "athletic", "olympique": "olympique", "manchester": "manchester", "utd": "united",
           "hotspur": "", "wanderers": "", "albion": "", "brighton & hove": "brighton"}


@lru_cache(maxsize=None)
def norm_name(name: str) -> str:
    s = str(name).lower()
    for a, b in (("ø", "o"), ("æ", "ae"), ("å", "a"), ("ß", "ss"), ("ł", "l"), ("đ", "d"), ("ı", "i"), ("œ", "oe")):
        s = s.replace(a, b)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.replace("&", " and ").replace("/", " ").replace("-", " ").replace("'", "").replace(".", "")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    toks = []
    for t in s.split():
        t = REPLACE.get(t, t)
        if t and t not in STOP and not re.fullmatch(r"\d{2,4}", t):
            toks.extend(t.split())
    return " ".join(toks)


def similarity(a: str, b: str) -> float:
    na, nb = norm_name(str(a)), norm_name(str(b))
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / len(ta | tb)
    contain = 0.9 if (ta <= tb or tb <= ta) else 0.0
    return max(SequenceMatcher(None, na, nb).ratio(), jac, contain)


def _vote(events: pd.DataFrame, tm_games: pd.DataFrame, rounds: int = 4) -> dict[int, tuple[int, float, float]]:
    """espn_id -> (club_id, votes for it, total votes).

    Games are matched on competition, date (+-1 day) and exact score. Where several games
    fit, the vote is split; later rounds drop candidates that contradict teams already
    identified, which resolves most of those ties."""
    played = tm_games.dropna(subset=["home_club_goals", "away_club_goals"])
    index = defaultdict(list)
    for c, d, gh, ga, h, a in zip(played.competition_id, played.date.dt.normalize(), played.home_club_goals,
                                  played.away_club_goals, played.home_club_id, played.away_club_id):
        index[(c, d, int(gh), int(ga))].append((int(h), int(a)))
    fin = events[(events.state == "post") & events.home_goals.notna()]
    matches = []
    for c, d, gh, ga, eh, ea in zip(fin.competition_id, pd.to_datetime(fin.date, utc=True).dt.tz_localize(None).dt.normalize(),
                                    fin.home_goals, fin.away_goals, fin.home_espn_id, fin.away_espn_id):
        cands = [x for off in (0, -1, 1) for x in index.get((c, d + pd.Timedelta(days=off), int(gh), int(ga)), [])]
        if cands:
            matches.append((int(eh), int(ea), cands))
    known: dict[int, int] = {}
    out = {}
    for _ in range(rounds):
        votes = defaultdict(lambda: defaultdict(float))
        for eh, ea, cands in matches:
            ok = [(h, a) for h, a in cands if known.get(eh, h) == h and known.get(ea, a) == a] or cands
            for h, a in ok:
                votes[eh][h] += 1 / len(ok)
                votes[ea][a] += 1 / len(ok)
        out = {}
        for espn_id, v in votes.items():
            club, w = max(v.items(), key=lambda kv: kv[1])
            out[espn_id] = (int(club), w, sum(v.values()))
        known = {e: c for e, (c, w, t) in out.items() if w >= 2 and w >= 0.6 * t}
    return out


def build_team_map(events: pd.DataFrame, tm_games: pd.DataFrame, clubs: pd.DataFrame,
                   existing: pd.DataFrame | None = None, verbose: bool = True) -> pd.DataFrame:
    teams = pd.concat([events[["home_espn_id", "home_name", "competition_id"]].set_axis(["espn_id", "espn_name", "comp"], axis=1),
                       events[["away_espn_id", "away_name", "competition_id"]].set_axis(["espn_id", "espn_name", "comp"], axis=1)])
    domestic = teams[~teams.comp.isin(["CL", "CLQ", "EL", "ELQ", "UCOL", "ECLQ", "USC"])]
    league_of = domestic.groupby("espn_id").comp.agg(lambda s: s.mode().iloc[0]).to_dict()
    names = teams.groupby("espn_id").espn_name.last().to_dict()

    rows = {}
    if existing is not None and len(existing):
        for r in existing.itertuples():
            if r.method == "new":
                continue  # try again: more data or a bigger name pool may identify it now
            rows[int(r.espn_id)] = dict(espn_id=int(r.espn_id), espn_name=r.espn_name, club_id=int(r.club_id),
                                        method=r.method, confidence=float(r.confidence))
    # results vote (overrides earlier name guesses, never earlier votes)
    for espn_id, (club, w, total) in _vote(events, tm_games).items():
        if w >= 2 and w >= 0.6 * total:
            prev = rows.get(espn_id)
            if prev is None or prev["method"] != "results":
                rows[espn_id] = dict(espn_id=espn_id, espn_name=names.get(espn_id, ""), club_id=club,
                                     method="results", confidence=round(w / total, 3))
    # one-to-one: if two ESPN ids claim a club, keep the stronger claim
    by_club = defaultdict(list)
    for r in rows.values():
        by_club[r["club_id"]].append(r)
    for club, rs in by_club.items():
        if len(rs) > 1 and club < NEW_CLUB_OFFSET:
            rs.sort(key=lambda r: (r["method"] == "results", r["confidence"]), reverse=True)
            for r in rs[1:]:
                del rows[r["espn_id"]]

    taken = {r["club_id"] for r in rows.values()}
    clubs = clubs.drop_duplicates("club_id")
    for espn_id, name in names.items():
        if espn_id in rows:
            continue
        league = league_of.get(espn_id)
        pool = clubs[~clubs.club_id.isin(taken)]
        best, best_s, thresh = None, 0.0, 0.88
        if league is not None:
            local = pool[pool.domestic_competition_id == league]
            if len(local):
                s = local.name.map(lambda n: similarity(name, n))
                if s.max() >= 0.72:
                    best, best_s, thresh = int(local.club_id.iloc[s.values.argmax()]), float(s.max()), 0.72
        if best is None and len(pool):
            s = pool.name.map(lambda n: similarity(name, n))
            if s.max() >= 0.88:
                best, best_s = int(pool.club_id.iloc[s.values.argmax()]), float(s.max())
        if best is not None:
            rows[espn_id] = dict(espn_id=espn_id, espn_name=name, club_id=best, method="name", confidence=round(best_s, 3))
            taken.add(best)
        else:
            rows[espn_id] = dict(espn_id=espn_id, espn_name=name, club_id=NEW_CLUB_OFFSET + int(espn_id),
                                 method="new", confidence=0.0)

    if TEAM_ALIASES.exists():
        for r in pd.read_csv(TEAM_ALIASES, comment="#").itertuples():
            rows[int(r.espn_id)] = dict(espn_id=int(r.espn_id), espn_name=names.get(int(r.espn_id), ""),
                                        club_id=int(r.club_id), method="manual", confidence=1.0)
    out = pd.DataFrame(list(rows.values())).sort_values("espn_name")
    if verbose:
        print(f"  team map: {len(out)} ESPN teams -> " + ", ".join(f"{k} {v}" for k, v in out.method.value_counts().items()))
    return out


def save(team_map: pd.DataFrame) -> None:
    TEAM_MAP.parent.mkdir(parents=True, exist_ok=True)
    team_map.to_csv(TEAM_MAP, index=False)


def load_saved() -> pd.DataFrame | None:
    return pd.read_csv(TEAM_MAP) if TEAM_MAP.exists() else None
