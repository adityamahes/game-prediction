# ⚽ Premier League ML Projects

Three machine-learning projects on Premier League data, built from the ideas in
[@ethandojo's reel](https://www.instagram.com/reel/Dd5LUlEN0U2/) "Premier League Coding Projects with AI/ML":

| # | Project | What it does | Stack |
|---|---------|--------------|-------|
| 1 | **Match outcome predictor** | Win / draw / loss probabilities for any fixture | Python, Pandas, scikit-learn, XGBoost |
| 2 | **Player value analyzer** | Estimates a player's market value from performance, flags over/undervalued players | Python, Pandas, scikit-learn, XGBoost |
| 3 | **AI player scout** | Finds a squad's weak spots and recommends signings within a budget, written up by an LLM | Python, Pandas, OpenAI or Anthropic API |

All three use one free, weekly-updated dataset: [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets)
(79k+ games, 37k+ players, 1.8M appearances, market-value history). No API keys or Kaggle account needed.

## Quick start

```bash
git clone https://github.com/adityamahes/premier-league-ml.git && cd premier-league-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make data     # downloads the dataset (tens of MB) into data/raw/
make match    # project 1
make value    # project 2
make scout CLUB="Arsenal" BUDGET=80m   # project 3
```

No internet? `make demo` runs everything on a built-in synthetic dataset with the same schema
(invented clubs and players), and `make test` runs the test suite on it.

## Results on real data

From the GitHub Actions run (`.github/workflows/ci.yml`, job "real data"). The match data in the download
runs to **24 May 2026**, so models are tested on the 2025/26 season.

**Match predictor**: trained 2013/14-2023/24, picked on 2024/25, tested on all 380 games of 2025/26:

| Model | Accuracy | Log loss | RPS |
|---|---|---|---|
| Baseline (class frequencies) | 42.6% | 1.084 | 0.228 |
| **Elo only** (chosen on validation) | 47.9% | **1.026** | **0.209** |
| Logistic regression, all features | 47.9% | 1.030 | 0.210 |
| XGBoost, all features | **48.7%** | 1.032 | 0.210 |

An Elo rating on its own is as good as the full feature set. That's common in football: Elo already
summarises form and strength, and the extra features mostly add noise with ~4,000 training games.

**Player value**: trained on top-5-league seasons, tested on 2025/26 end-of-season values:

| Model | R² (log value) | Median error | Within ±25% |
|---|---|---|---|
| Ridge regression | 0.69 | 43% | 28% |
| **XGBoost** | **0.76** | **36%** | **34%** |

The biggest drivers are age, share of club minutes, playing in the Premier League and club goal difference.
The "overvalued" list is mostly young players priced on potential (e.g. 20-year-olds with few minutes) and
players who've just moved abroad, which the model can't see. That's a known limit, not a bug.

---

## 1) Match outcome predictor

```bash
python -m match_predictor.train
python -m match_predictor.predict --home Arsenal --away Chelsea
python -m match_predictor.predict --fixtures my_fixtures.csv   # columns: home,away[,date]
```

**Features** (the "possible factors" from the video), all computed only from games *before* the match:

| Factor | Feature |
|---|---|
| past matches | points, goals scored and conceded over the last 5 and 10 games |
| goal stats / defense | season-to-date points per game and goal difference per game |
| home field | home side's last 5 home games vs away side's last 5 away games; home advantage is built into the Elo model |
| matchups | head-to-head points over the last 5 meetings |
| strengths / weaknesses | Elo rating updated after every match, market value of recent lineups |
| fatigue | days since each team's last game in *any* competition (cups, Europe) |

**Evaluation** is chronological: models are chosen on one season and tested on the most recent complete season,
which they never saw. It compares a prior-only baseline, Elo only, logistic regression and gradient boosting
(XGBoost), reporting accuracy, log loss and the ranked probability score (RPS).

Expect roughly 48-53% accuracy depending on the season (bookmakers manage low-to-mid 50s): about a quarter of
games are draws and football is low-scoring and noisy, so nobody gets 80%. Log loss and RPS are the fairer scores because
they reward well-calibrated probabilities, not just the right pick. A test checks that the features cannot leak
the result of the match itself.

## 2) Player value analyzer

```bash
python -m player_value.train                    # trains on the top-5 European leagues
python -m player_value.analyze                  # Premier League: most under/overvalued players + chart
python -m player_value.analyze --player "Saka"  # one player
```

One row per player per season: age, position, foot, height, share of club minutes, goals / assists / cards per 90,
club strength (points and goal difference per game), European football, and last season's numbers. The target is
the market value at the end of that season, modelled on a log scale so a €5m miss on a €10m player counts as much
as a €50m miss on a €100m one. The output lists the biggest gaps between the model and the market, and saves a
CSV plus a scatter chart to `outputs/`.

A "gap" doesn't mean the market is wrong: the model can't see injuries, contracts, hype or potential. It's a list
of players worth a closer look.

## 3) AI player scout

```bash
python -m scout --club Arsenal --budget 80m
python -m scout --club "Man Utd" --budget 120m --max-age 26 --needs 2
```

1. **Squad analysis**: players are split into 8 position groups. Each group is scored on starter quality
   (vs the rest of the squad and vs the same group at every other club), depth, starters aged 31+ and
   contracts that expire within a year.
2. **Shortlist**: players from Europe's top-5 leagues for the neediest positions, within budget and age limit,
   ranked on position-specific performance, whether they'd be an upgrade, and (if project 2 is trained) how
   undervalued the value model thinks they are.
3. **Report**: an LLM writes the scouting report from those numbers and is told not to add facts from memory.

| Environment variable | Effect |
|---|---|
| `OPENAI_API_KEY` | use OpenAI (model: `OPENAI_MODEL`, default `gpt-4o-mini`) |
| `ANTHROPIC_API_KEY` | use Claude (model: `ANTHROPIC_MODEL`, default `claude-sonnet-5-5`) |
| neither | plain template report, so the tool still works |

Choose explicitly with `--llm openai|anthropic|none`. Reports are saved to `outputs/scout_<club>.md`.

---

## Layout

```
common/            data download + caching, club-name matching, model factories, synthetic data
match_predictor/   features.py, train.py, predict.py
player_value/      features.py, train.py, analyze.py
scout/             squad.py, recommend.py, report.py, __main__.py
tests/             end-to-end tests on synthetic data
.github/workflows  CI: tests on every push, plus a run of all three projects on the real data
```

Club names are matched loosely (`arsenal`, `man utd`, `spurs`, `wolves`). The code uses XGBoost when it's
installed and falls back to scikit-learn's `HistGradientBoosting` otherwise.

## Ideas to take it further

- Add bookmaker odds ([football-data.co.uk](https://www.football-data.co.uk/englandm.php)) as a feature and as the benchmark to beat
- Use expected goals (xG) instead of goals for form features
- Predict exact scores with a Poisson / Dixon-Coles model and simulate the rest of the season
- Track the predictor's accuracy week by week through the current season
- Give the scout a web UI with Streamlit

## Notes

Data © Transfermarkt, collected by the transfermarkt-datasets project; check its terms before any commercial use.
This is a learning project: please don't use it for betting.
