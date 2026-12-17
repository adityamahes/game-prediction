"""AI Player Scout: analyse a squad and recommend signings within a budget.

    python -m scout --club "Real Madrid" --budget 100m
    python -m scout --club Arsenal --budget 80m
    python -m scout --club "Man Utd" --budget 120m --max-age 26 --needs 2 --llm anthropic
    python -m scout --club Northbridge --budget 50m --synthetic

Steps: find the club's weakest position groups (quality vs the rest of the
squad and the league, depth, ageing starters, expiring contracts), rank
affordable players from Europe's top leagues for those positions, then have an
LLM write the scouting report (or a template when no API key is set).
The report is saved to outputs/scout_<club>.md.
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

from common.data import MODELS_DIR, OUTPUTS_DIR, PREMIER_LEAGUE, TOP5_LEAGUES, load, resolve_club, short_name
from player_value.features import build_player_seasons
from scout.recommend import recommend
from scout.report import build_payload, llm_report
from scout.squad import GROUP_NAMES, analyze_squad


def parse_money(text: str) -> float:
    m = re.fullmatch(r"\s*€?\s*([\d.]+)\s*([kmb]?)\s*", str(text).lower())
    if not m:
        raise argparse.ArgumentTypeError(f"can't read budget '{text}' (try 80m or 80000000)")
    return float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m.group(2)]


def run(club: str, budget: float, max_age: float = 30, needs: int = 3, league: str | None = None,
        leagues: list[str] | None = None, llm: str = "auto", synthetic: bool | None = None, quiet: bool = False):
    leagues = leagues or TOP5_LEAGUES
    say = (lambda *a: None) if quiet else print
    games = load("games", synthetic)
    players = load("players", synthetic)
    clubs = load("clubs", synthetic)
    if league is None:  # any club: prefer this season's Champions League clubs, then everyone
        cl = games[games.competition_id == "CL"]
        cl_ids = set(cl[cl.season == cl.season.max()][["home_club_id", "away_club_id"]].values.ravel())
        try:
            row = resolve_club(club, clubs[clubs.club_id.isin(cl_ids)])
        except ValueError:
            row = resolve_club(club, clubs)
        league = row.domestic_competition_id
    lg = games[games.competition_id == league]
    season = int(lg.season.max())
    league_ids = sorted(set(lg[lg.season == season][["home_club_id", "away_club_id"]].values.ravel()))
    row = resolve_club(club, clubs[clubs.club_id.isin(league_ids)])
    club_name = short_name(row["name"])
    ref_date = pd.to_datetime(games.date).max()

    say(f"Analysing {club_name} ({season}/{str(season + 1)[-2:]})...")
    need_table = analyze_squad(int(row.club_id), players, league_ids, season, ref_date)
    if not quiet:
        show = need_table[["position", "players", "best_player", "starter_value", "starter_age", "league_rank",
                           "aging_starters", "need_score"]].copy()
        show["starter_value"] = (show.starter_value / 1e6).round(1).astype(str) + "m"
        show["starter_age"] = show.starter_age.round(1)
        print(show.to_string(index=False))

    ps = build_player_seasons(sorted(set(leagues) | {league}), synthetic)
    value_model = None
    model_path = MODELS_DIR / f"player_value{'_synthetic' if synthetic else ''}.joblib"
    if model_path.exists():
        import joblib

        value_model = joblib.load(model_path)
    else:
        say("  (tip: run `python -m player_value.train` first to add undervaluation to the ranking)")

    top_needs = need_table.head(needs)
    say(f"\nScouting for: {', '.join(top_needs.position)} | budget €{budget / 1e6:.0f}m | max age {max_age:.0f}")
    shortlist = recommend(top_needs, int(row.club_id), players, ps, season, budget, max_age, leagues,
                          value_model=value_model)
    if shortlist.empty:
        say("No candidates fit these constraints. Try a bigger budget, higher age limit or more leagues.")
        return need_table, shortlist, None
    shortlist = shortlist.assign(club=shortlist.current_club_name.map(short_name),
                                 position_name=shortlist.group.map(GROUP_NAMES))

    payload = build_payload(club_name, season, budget, need_table, shortlist)
    report, source = llm_report(payload, llm)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", club_name.lower()).strip("_")
    path = OUTPUTS_DIR / f"scout_{slug}{'_synthetic' if synthetic else ''}.md"
    path.write_text(report + f"\n\n---\n_Report written by: {source}_\n", encoding="utf-8")
    say(f"\n{report}\n\n(report by {source}; saved to {path.relative_to(OUTPUTS_DIR.parent)})")
    return need_table, shortlist, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--club", required=True)
    ap.add_argument("--budget", type=parse_money, default=parse_money("60m"), help="e.g. 80m (default 60m)")
    ap.add_argument("--max-age", type=float, default=30)
    ap.add_argument("--needs", type=int, default=3, help="how many position groups to scout for")
    ap.add_argument("--league", default=None, help="the club's league (default: worked out from the club)")
    ap.add_argument("--leagues", default=",".join(TOP5_LEAGUES), help="leagues to scout in")
    ap.add_argument("--llm", choices=["auto", "openai", "anthropic", "none"], default="auto")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    run(a.club, a.budget, a.max_age, a.needs, a.league, a.leagues.split(","), a.llm, True if a.synthetic else None)


if __name__ == "__main__":
    main()
