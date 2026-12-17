# What the research says about predicting football results

A short survey done before choosing which models to try, and what each finding became in this repo.

| Finding | Source | What we did |
|---|---|---|
| Condensing match history into team **ratings** and feeding them to **gradient-boosted trees** was the most consistent winner. XGBoost on pi-ratings won the 2017 Soccer Prediction Challenge (RPS 0.2063, accuracy 52.4%). | Hubáček, Šourek & Železný (2019), *Machine Learning* 108; Bunker, Yeung & Fujii (2024), [arXiv 2403.07669](https://arxiv.org/abs/2403.07669) | Added **pi-ratings** as features; boosted trees (XGBoost) and **CatBoost** candidates |
| **Pi-ratings** (separate home and away ratings learned from goal-difference errors) outperformed Elo variants in the original study. | Constantinou & Fenton (2013), *J. Quant. Analysis in Sports* 9(1) | `ucl/features.py`: pi-ratings updated after every game in every competition |
| A simple **ordered logit on Elo** scored a better RPS (0.2035) than the ML entries on the same benchmark. | Robberechts & Davis, as tabulated in Bunker et al. (2024) | `ordered_logit` model |
| **CatBoost + pi-ratings** beat deep models (Transformer, LSTM, GRU + MLP) for win/draw/loss probabilities. | Yeung, Bunker, Umemoto & Fujii (2023), [arXiv 2309.14807](https://arxiv.org/abs/2309.14807) | `catboost` and a small `neural_net` to check this on Champions League data |
| **k-nearest neighbours** on rating features topped the 2017 challenge; kNN and neural nets did well again in 2023. | Berrar, Lopes & Dubitzky (2019, 2024), *Machine Learning* 108 / 113 | `knn` model |
| For the **new Champions League format**, a **Dixon–Coles** goals model driven by Elo difference beat independent and bivariate Poisson out of sample (log score 0.897 on 2025/26). | [arXiv 2508.20075](https://arxiv.org/abs/2508.20075) | `dixon_coles` model (Poisson goals + low-score dependence ρ) |
| **Recent form adds little beyond Elo** in most leagues; bookmakers' closing odds still beat the models. | [arXiv 2612.16804](https://arxiv.org/abs/2612.16804) (Dec 2026) | Matches our own ablation (form ≈ 0). No free Champions League odds feed, so odds aren't used |
| Blends of different model families usually beat the best single model. | General forecasting practice | `stacked`: weights learned only from earlier seasons' predictions |

Metrics follow the literature: **log loss** (main), **RPS** (ranked probability score, the challenge metric) and accuracy.
Results of the comparison on real data are in `state/backtest.json` and the README.

## Result on Champions League data

Walk-forward over 2021/22-2025/26 (753 games): boosted trees 0.898 log loss (59.6%), ensemble 0.901, Poisson
and Dixon-Coles 0.903, stacked 0.903, CatBoost 0.906, ordered logit 0.911, Elo only 0.917, kNN 0.917, neural
net 0.927. The best five are within noise of each other. As in the literature, rating-style features plus
trees or goal models work best, and deep models don't help on this much data. Pi-ratings added nothing on top of
a tuned global Elo here. The next real gains need new information (odds, xG, line-ups), not new model families.
