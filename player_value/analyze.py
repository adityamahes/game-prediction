"""Find over- and undervalued players: model estimate vs current market value.

    python -m player_value.analyze                       # players at Champions League clubs
    python -m player_value.analyze --league GB1          # Premier League only
    python -m player_value.analyze --player "Bukayo Saka"
    python -m player_value.analyze --league ES1 --top 20

Writes outputs/player_value_<league>.csv and a scatter chart
outputs/player_value_<league>.png.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from common.data import MODELS_DIR, OUTPUTS_DIR, PREMIER_LEAGUE, load, short_name
from player_value.features import build_player_seasons, design_matrix


def fmt_eur(v: float) -> str:
    if pd.isna(v):
        return "-"
    return f"€{v / 1e6:.1f}m" if v >= 1e6 else f"€{v / 1e3:.0f}k"


def load_model(synthetic: bool | None):
    tag = "_synthetic" if synthetic else ""
    path = MODELS_DIR / f"player_value{tag}.joblib"
    if not path.exists():
        raise SystemExit(f"{path} not found. Train first: python -m player_value.train"
                         + (" --synthetic" if synthetic else ""))
    return joblib.load(path)


def score_players(league: str = "CL", season: int | None = None, synthetic: bool | None = None,
                  min_share: float = 0.25, bundle: dict | None = None, ps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Model value for every regular player in ``league`` in ``season`` (default: latest)."""
    bundle = bundle or load_model(synthetic)
    if ps is None:
        ps = build_player_seasons(sorted(set(bundle["leagues"]) | ({league} - {"CL"})), synthetic)
    if league == "CL":  # every player at a club in this season's Champions League (top-5 leagues)
        games = load("games", synthetic)
        cl = games[games.competition_id == "CL"]
        ids = set(cl[cl.season == cl.season.max()][["home_club_id", "away_club_id"]].values.ravel())
        season = season or int(ps.season.max())
        rows = ps[ps.club_id.isin(ids) & (ps.season == season) & (ps.minutes_share >= min_share)].copy()
    else:
        season = season or int(ps[ps.league_id == league].season.max())
        rows = ps[(ps.league_id == league) & (ps.season == season) & (ps.minutes_share >= min_share)].copy()
    rows = rows[rows.current_value.notna() & rows.age.notna()]
    model = bundle["model"]
    if season <= bundle["trained_through_season"]:
        # this season was in the training data: refit without it so every estimate is out-of-sample
        from player_value.train import MIN_MINUTES, make_model

        train = ps[ps.league_id.isin(bundle["leagues"]) & (ps.season != season) & (ps.minutes >= MIN_MINUTES)
                   & ps.value_end_of_season.notna() & ps.age.notna()]
        model = make_model(bundle["model_name"]).fit(design_matrix(train, bundle["columns"]),
                                                     np.log1p(train.value_end_of_season))
    rows["model_value"] = np.expm1(model.predict(design_matrix(rows, bundle["columns"])))
    rows["value_gap_pct"] = rows.model_value / rows.current_value - 1
    return rows.sort_values("value_gap_pct", ascending=False)


def plot(rows: pd.DataFrame, path, title: str, n_labels: int = 6) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7), dpi=130)
    colors = {"Goalkeeper": "#7f7f7f", "Defender": "#2a6fdb", "Midfield": "#2ca02c", "Attack": "#d62728"}
    for pos, grp in rows.groupby("position"):
        ax.scatter(grp.current_value / 1e6, grp.model_value / 1e6, s=18, alpha=0.7,
                   color=colors.get(pos, "#9467bd"), label=pos)
    lo, hi = 0.3, max(rows.current_value.max(), rows.model_value.max()) / 1e6 * 1.3
    ax.plot([lo, hi], [lo, hi], color="#444", lw=1, ls="--", label="model = market")
    for _, r in pd.concat([rows.head(n_labels), rows.tail(n_labels)]).iterrows():
        ax.annotate(r["name"], (r.current_value / 1e6, r.model_value / 1e6), fontsize=7,
                    xytext=(4, 2), textcoords="offset points")
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), title=title,
           xlabel="Current market value (€m, log scale)", ylabel="Model estimate (€m, log scale)")
    ax.text(0.02, 0.97, "above the line: model says undervalued", transform=ax.transAxes, fontsize=8, va="top")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(alpha=0.2, which="both")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", default="CL", help="CL = all players at this season's Champions League clubs, or a league id like GB1")
    ap.add_argument("--season", type=int, help="season start year (default: latest)")
    ap.add_argument("--player", help="look up one player by name")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-value", type=float, default=2.0, help="only rank players worth at least this many €m")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args(argv)
    synthetic = True if args.synthetic else None

    rows = score_players(args.league, args.season, synthetic, min_share=0.0 if args.player else 0.25)
    season = int(rows.season.iloc[0]) if len(rows) else args.season
    if args.player:
        hit = rows[rows.name.str.contains(args.player, case=False, na=False)]
        if hit.empty:
            raise SystemExit(f"No player matching '{args.player}' in {args.league} {season}.")
        for _, r in hit.iterrows():
            print(f"{r['name']} ({r.sub_position}, age {r.age:.0f}, {short_name(r.current_club_name)})")
            print(f"  season {season}: {r.games:.0f} games, {r.minutes:.0f} min ({r.minutes_share:.0%} of club minutes),"
                  f" {r.goals:.0f} goals, {r.assists:.0f} assists")
            print(f"  market value {fmt_eur(r.current_value)} | model estimate {fmt_eur(r.model_value)}"
                  f" | gap {r.value_gap_pct:+.0%}")
        return hit

    rows = rows[rows.current_value >= args.min_value * 1e6]
    view = rows.assign(club=rows.current_club_name.map(short_name), age=rows.age.round(0).astype(int),
                       market=rows.current_value.map(fmt_eur), model=rows.model_value.map(fmt_eur),
                       gap=(rows.value_gap_pct * 100).round(0).astype(int).astype(str) + "%")
    cols = ["name", "club", "sub_position", "age", "minutes_share", "ga_p90", "market", "model", "gap"]
    view["minutes_share"] = (view.minutes_share * 100).round(0).astype(int).astype(str) + "%"
    view["ga_p90"] = view.ga_p90.round(2)
    print(f"\n{len(rows)} regular players worth €{args.min_value:g}m+ in {args.league} "
          f"{season}/{str(season + 1)[-2:]} (all estimates are out-of-sample)")
    print(f"\nMost UNDERVALUED (model > market):\n{view.head(args.top)[cols].to_string(index=False)}")
    print(f"\nMost OVERVALUED (model < market):\n{view.tail(args.top).iloc[::-1][cols].to_string(index=False)}")

    OUTPUTS_DIR.mkdir(exist_ok=True)
    tag = "_synthetic" if synthetic else ""
    out_csv = OUTPUTS_DIR / f"player_value_{args.league}{tag}.csv"
    rows.drop(columns=["date_of_birth"], errors="ignore").to_csv(out_csv, index=False)
    png = OUTPUTS_DIR / f"player_value_{args.league}{tag}.png"
    plot(rows, png, f"Model value vs market value, {args.league} {season}/{str(season + 1)[-2:]}")
    print(f"\nSaved {out_csv.relative_to(OUTPUTS_DIR.parent)} and {png.relative_to(OUTPUTS_DIR.parent)}")
    return rows


if __name__ == "__main__":
    main()
