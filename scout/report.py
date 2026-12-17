"""Turn the squad analysis and shortlist into a scouting report.

With an API key set, an LLM writes the report from the numbers (it is told to
use only the data given, not its own memory of players):
    OPENAI_API_KEY     -> OpenAI    (model: $OPENAI_MODEL, default gpt-4o-mini)
    ANTHROPIC_API_KEY  -> Anthropic (model: $ANTHROPIC_MODEL, default claude-sonnet-5-5)
Without a key, a plain template report is written instead, so the tool always works.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

SYSTEM_PROMPT = (
    "You are the chief scout of a football club. Write a concise, practical scouting report for the "
    "sporting director in Markdown. Use ONLY the data provided: do not add facts, stats or opinions about "
    "players from your own memory, because the data may be newer than your knowledge. Every claim should "
    "be traceable to a number in the data. Structure: 1) Squad strengths, 2) Weaknesses and why, "
    "3) Recommended signings (top 3, with the reasoning and price, and total spend vs budget), "
    "4) Alternatives and risks (age, small sample sizes, league differences). Keep it under 450 words."
)


def _eur(v) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"€{v / 1e6:.1f}m" if v >= 1e6 else f"€{v / 1e3:.0f}k"


def build_payload(club: str, season: int, budget: float, needs: pd.DataFrame, shortlist: pd.DataFrame) -> dict:
    squad = [dict(position=r.position, players=int(r.players), best_player=r.best_player,
                  starter_value=_eur(r.starter_value), starter_avg_age=round(r.starter_age, 1),
                  starters_vs_rest_of_squad_position_adjusted=f"{np.expm1(-r.gap_to_squad) if r.gap_to_squad > -5 else 0:+.0%}",
                  league_rank=f"{int(r.league_rank)}/{int(r.league_clubs)}", aging_starters=int(r.aging_starters),
                  expiring_contracts=int(r.expiring_contracts), need_score=round(r.need_score, 2))
             for r in needs.itertuples()]
    targets = [dict(name=r.name, position=r.position_name, club=r.club, league=r.league_id, age=round(r.age, 1),
                    market_value=_eur(r.market_value_in_eur), model_value=_eur(r.model_value),
                    league_minutes_share=f"{r.minutes_share:.0%}", goals=int(r.goals), assists=int(r.assists),
                    goal_involvements_per90=round(r.ga_p90, 2), club_points_per_game=round(r.club_ppg, 2),
                    stats_season=int(r.season), score=round(r.score, 2))
               for r in shortlist.itertuples()]
    return dict(club=club, season=f"{season}/{str(season + 1)[-2:]}", transfer_budget=_eur(budget),
                squad_by_position=squad, shortlist=targets)


def _provider(choice: str) -> str:
    if choice != "auto":
        return choice
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "none"


def llm_report(payload: dict, provider: str = "auto") -> tuple[str, str]:
    """Return (report_markdown, source)."""
    provider = _provider(provider)
    user = "Write the scouting report for this data:\n\n" + json.dumps(payload, indent=1)
    try:
        if provider == "openai":
            from openai import OpenAI

            model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
            resp = OpenAI().chat.completions.create(
                model=model, temperature=0.4,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}])
            return resp.choices[0].message.content, f"OpenAI {model}"
        if provider == "anthropic":
            import anthropic

            model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
            resp = anthropic.Anthropic().messages.create(
                model=model, max_tokens=1500, system=SYSTEM_PROMPT, messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text"), f"Anthropic {model}"
    except ImportError as exc:
        print(f"  ({provider} package not installed: {exc}. pip install {provider}. Using template report.)")
    except Exception as exc:  # network, auth, model name...
        print(f"  (LLM call failed: {exc}. Using template report.)")
    return template_report(payload), "template (no LLM)"


def template_report(p: dict) -> str:
    squad = p["squad_by_position"]
    strong = sorted(squad, key=lambda r: r["need_score"])[:3]
    weak = sorted(squad, key=lambda r: -r["need_score"])[:3]
    lines = [f"# Scouting report: {p['club']} ({p['season']})", f"Budget: **{p['transfer_budget']}**", "",
             "## Strengths"]
    lines += [f"- **{r['position']}**: league rank {r['league_rank']}, led by {r['best_player']} "
              f"(starters avg {r['starter_value']}, age {r['starter_avg_age']})" for r in strong]
    lines += ["", "## Weaknesses"]
    for r in weak:
        why = [f"league rank {r['league_rank']}"]
        gap = r["starters_vs_rest_of_squad_position_adjusted"]
        if gap.startswith("-"):
            why.append(f"starters {gap.lstrip('-')} below the rest of the XI (adjusted for position)")
        if r["aging_starters"]:
            why.append(f"{r['aging_starters']} starter(s) aged 31+")
        if r["expiring_contracts"]:
            why.append(f"{r['expiring_contracts']} contract(s) expiring within a year")
        lines.append(f"- **{r['position']}** ({r['players']} players): " + ", ".join(why))
    lines += ["", "## Shortlist", "| Player | Pos | Club | Age | Value | Model value | G+A/90 | Minutes |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {t['name']} | {t['position']} | {t['club']} | {t['age']:.0f} | {t['market_value']} | "
              f"{t['model_value']} | {t['goal_involvements_per90']} | {t['league_minutes_share']} |"
              for t in p["shortlist"]]
    lines += ["", "_Template report. Set OPENAI_API_KEY or ANTHROPIC_API_KEY for an AI-written analysis._"]
    return "\n".join(lines)
