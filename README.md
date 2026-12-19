# Game prediction: models that keep learning

Predicts every upcoming **Champions League, Premier League, La Liga and NBA** game, simulates the rest of
each season, forecasts the football transfer market, and **learns from every new result**. A scheduled
GitHub Action pulls live scores, checks its earlier predictions against what happened, retrains, and
commits what it learned to this repo.

**→ Dashboard: [adityamahes.github.io/game-prediction](https://adityamahes.github.io/game-prediction/)** · full report: [`state/REPORT.md`](state/REPORT.md) · transfers: [`state/transfers/REPORT.md`](state/transfers/REPORT.md)

Started from [@ethandojo's reel](https://www.instagram.com/reel/Dd5LUlEN0U2/) of AI/ML football project ideas.

## What it does

| | |
|---|---|
| **Football predictions** | Home win / draw / away win, expected goals and the likeliest score for the Champions League, Premier League and La Liga, each with its own model chosen by backtest |
| **NBA predictions** | Win probability and projected margin for every game in the next week (538-style Elo plus season, form, rest and head-to-head inputs) |
| **Season outlook** | 5,000 simulations of each season: Champions League rounds, league titles / top 4 / relegation, NBA seeds, play-in, play-offs and the title |
| **Team sheets** | Line-ups, injuries, form, home/away records, head-to-head, scorers and schedule beside every game |
| **Paper bets** | $100 on the model's pick for every game in all four competitions, settled at DraftKings' closing moneyline (from ESPN). One chart per competition (last 7, 30, 90 days or the season) with model changes marked, plus a variant that only bets when the model gives the pick a better chance than the odds do. No real money, and odds never feed a model |
| **Transfer market** | For players at Champions League clubs: market value in 12 months and the chance they change clubs |
| **Live learning** | Every few hours, and every ~20 minutes while games are on: results in, predictions scored, models and calibration refit |
| **Self-tuning** | Every Monday: walk-forward backtests re-pick each model, then a nested search for anything more accurate |

## NBA

`python -m nba` (part of every workflow run). Data: ESPN's public scoreboard, ten seasons cached in
`state/nba/`. Inputs: Elo with margin of victory (K 20, home court 100, 25% regression each summer), win
share and point differential this season, home/road records, last-10 margin, rest and back-to-backs,
recent head-to-head. Candidate models (logistic regression, a ridge margin model, boosted trees, their
average, and Elo alone) are compared on the last three finished seasons; the winner is Platt-calibrated.
The season simulation plays every remaining game, then the play-in and best-of-seven rounds.

## How it learns

```
 ESPN live scores ──┐                         ┌──> state/REPORT.md, predictions.csv
 (results, fixtures)│   ┌───────────────┐     │
                    ├──>│ 1 merge games │     │   ┌──────────────────────────────┐
 Transfermarkt ─────┘   │ 2 score ledger│─────┼──>│ ledger.csv: every prediction │
 (2012-2026 history)    │ 3 learn       │     │   │ made, then what happened     │
                        │ 4 predict     │     │   └──────────────┬───────────────┘
                        │ 5 simulate    │     │                  │ mistakes feed
                        └───────▲───────┘     │                  │ calibration
                                └─────────────┴──────────────────┘
```

Three mechanisms let it learn from results, and from its mistakes:

1. **Elo updates after every game** (domestic leagues, cups and Europe). Updates are proportional to the
   surprise: a shock result moves ratings a lot, an expected one barely at all.
2. **The model is refit on all games up to now** each run, so the newest results are in the training data.
3. **Calibration learns from logged mistakes.** Every prediction goes in `state/ledger.csv` before kickoff
   and is scored afterwards. A temperature and draw adjustment are refit on those scored predictions plus the
   backtest's out-of-sample predictions, with live and recent ones counting most. If the model keeps
   over-rating favourites or misjudging draws, this corrects it.

On top of that, the weekly re-tune can change the whole setup if the backtests say something else now works better.
Finished games with no logged prediction, such as this season's games before the system existed or a missed
run, are **backfilled**: replayed using only data from before that day, then scored. They're labelled in the ledger.

## Finding the patterns: walk-forward backtests

`python -m ucl.backtest` replays the last 5 seasons (2021/22 to 2025/26, 753 Champions League games). For each
season it trains only on earlier seasons and predicts that season's games, exactly as if live. It searches:

- **Elo settings:** K factor, home advantage, weight of European games, summer regression, promoted-club penalty
- **Models** (chosen after a literature review, see [docs/RESEARCH.md](docs/RESEARCH.md)): Elo only · ordered logit · logistic
  regression · boosted trees (XGBoost) · CatBoost · Poisson goals · Dixon-Coles · k-nearest neighbours · neural net ·
  simple ensemble · stacked blend with weights learned from earlier seasons
- **Ratings as features:** Elo and pi-ratings (separate home/away strength learned from goal differences)
- **Training scope:** Champions League only · plus Europa/Conference League · plus all qualifiers
- **History:** last 5 or 10 seasons · **Recency:** equal weights, or halving every 3 seasons
- **Feature groups:** each one is dropped in turn, and any group that makes predictions worse is removed

**Result (5 test seasons, 753 games):** every model from the literature review, same setup (stage 1), then the
best three tuned (stage 2):

| Model | Correct | Log loss | RPS |
|---|---|---|---|
| **Boosted trees (XGBoost), 10 seasons of European games: chosen** | **59.6%** | **0.898** | **0.189** |
| Ensemble (logistic + Poisson + boosted trees) | 59.5% | 0.901 | 0.190 |
| Poisson goals | 59.4% | 0.903 | 0.191 |
| Dixon-Coles | 59.4% | 0.903 | 0.191 |
| Stacked blend (weights from earlier seasons) | 59.6% | 0.903 | 0.190 |
| CatBoost | 58.8% | 0.906 | 0.191 |
| Ordered logit | 58.8% | 0.911 | 0.192 |
| Logistic regression | 59.6% | 0.913 | 0.193 |
| Elo only | 58.4% | 0.917 | 0.195 |
| k-nearest neighbours | 58.0% | 0.917 | 0.194 |
| Neural net | 58.6% | 0.927 | 0.196 |

What the search found:
- **The models converge.** Ten quite different approaches land within 0.03 log loss of each other, and the top five
  within 0.005, which is about the noise level for 753 games. This matches the literature: with results and
  squad values as inputs, about 0.90 log loss / 60% correct is close to the ceiling for the Champions League. (An
  out-of-sample Dixon-Coles study on the 2025/26 league phase scored 0.897, see docs/RESEARCH.md.)
- **Squad market value is the most useful extra signal**, then Champions League experience, match stage (knockout,
  second leg, first-leg score) and Elo. Recent form and pi-ratings add nothing once Elo is known, and league
  strength makes predictions worse, so it is dropped automatically.
- **Blending didn't help**: weights learned on earlier seasons didn't carry over, so the stacked blend scored
  slightly worse than the best single model.
- **More data beats more specific data**: Europa and Conference League games help, and 10 seasons beat 5.
- The neural net and kNN, strong in the generic Soccer Prediction Challenges, do worse here: there are only
  a few thousand European games to learn from.
- To do clearly better, the models would need information they don't have yet: bookmaker odds, expected goals
  (xG), or confirmed line-ups and injuries.

Log loss is the main score: it rewards honest probabilities, not just picking the winner. Guessing 1/3 each
scores 1.099, and lower is better. Full results are in `state/backtest.json`.

**Transfer market** (backtest: snapshot of 1 Jan 2025, outcomes 12 months later, 9,584 players): value
forecasts beat "value stays the same" by about 14% (mean absolute log error 0.358 vs 0.418) and get the
direction right 71% of the time. Of the 10% of players rated most likely to move, 74% did, against a 45% base rate (AUC 0.66).

## Data

| Source | What | Freshness |
|---|---|---|
| [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) | 14 seasons of games in 60+ competitions, lineups, market values, transfers | The current copy stops in mid-2026; re-downloaded weekly |
| ESPN odds (sports.core.api.espn.com) | DraftKings closing moneyline for each finished game, used only to settle the paper bets | After each game |
| ESPN public scoreboard | Results and fixtures for the Champions League, its qualifiers, the Europa and Conference Leagues and 29 domestic leagues | Every run |

The two sources number teams differently. ESPN teams are matched to Transfermarkt clubs by **comparing
results**: the same game in both sources has the same date, competition and score. Clubs that haven't played
in the overlap period are matched by name, and anything unknown starts as a new club. Fixes can go in
`ucl/team_aliases.csv` (columns `espn_id,club_id`). The mapping is in `state/team_map.csv`.

## Telegram alerts (free)

Get a preview on match days, results with whether the model called them, and a Monday outlook:

1. In Telegram, message **@BotFather**, send `/newbot`, pick a name. It replies with a token.
2. In this repo: **Settings → Secrets and variables → Actions → New repository secret**, name `TELEGRAM_BOT_TOKEN`,
   paste the token.
3. Send your new bot any message (e.g. "hi"). Within a few hours, on the next scheduled run, it replies "Connected!"
   (or start a run from the Actions tab).

Your chat id and alert history stay in the workflow cache, not in this public repo.

## Run it yourself

```bash
git clone https://github.com/adityamahes/game-prediction.git && cd game-prediction
pip install -r requirements.txt
make data        # Transfermarkt history
make tune        # walk-forward backtests -> state/model_config.json (a few minutes)
make learn       # live results, score, retrain, predict -> state/REPORT.md
make transfers   # transfer market forecasts -> state/transfers/
make scout CLUB="Bayern" BUDGET=80m   # squad needs + signing shortlist (LLM report with an API key)
make test        # offline tests on synthetic data
```

On GitHub it all runs by itself (`.github/workflows/learn.yml`). You can also start it from the **Actions** tab
with **Run workflow** and tick "re-tune" or "transfers".

## Layout

```
ucl/               Champions League system
  live.py            ESPN feed (cached in state/live_events.csv)
  teams.py           ESPN -> Transfermarkt team matching
  games.py           merged game history
  features.py        global Elo + match features (one pass over every game)
  models.py          candidate models + calibration
  backtest.py        walk-forward search for the best setup
  learn.py           the learning loop + report
  simulate.py        season Monte Carlo
transfer_market/   12-month value and move forecasts
player_value/      what a player "should" be worth on current performance (Champions League clubs by default)
scout/             squad weak spots + signing shortlist + LLM scouting report (any club)
state/             everything the system has learned (committed by the workflow)
```

## Limits

- The knockout bracket in the simulation is seeded, without the real draw's randomness, so title odds are approximate.
- Transfer forecasts can only be as fresh as the Transfermarkt data. The live feed has no market values.
- Squad value uses the last known lineups, so a big January signing only counts once he has played.
- Learning project: please don't bet with it.
