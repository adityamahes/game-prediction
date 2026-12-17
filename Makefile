PY ?= python
CLUB ?= Real Madrid
BUDGET ?= 100m

.PHONY: install data tune learn transfers value scout demo test clean

install:
	$(PY) -m pip install -r requirements.txt

data:       ## download the Transfermarkt history into data/raw
	$(PY) -c "from common.data import download; download()"

tune:       ## walk-forward backtests over past Champions League seasons -> picks the best model
	$(PY) -m ucl.backtest

learn:      ## pull live results, score past predictions, retrain, predict upcoming games
	$(PY) -m ucl.learn

transfers:  ## 12-month market value + move forecasts for players at Champions League clubs
	$(PY) -m transfer_market

value:      ## which players at Champions League clubs look over/undervalued right now
	$(PY) -m player_value.train
	$(PY) -m player_value.analyze

scout:      ## e.g. make scout CLUB="Bayern" BUDGET=80m
	$(PY) -m scout --club "$(CLUB)" --budget $(BUDGET)

demo:       ## everything offline on synthetic data
	$(PY) -m ucl.backtest --synthetic --quick
	$(PY) -m ucl.learn --synthetic
	$(PY) -m transfer_market --synthetic --min-value 100000

test:
	$(PY) -m pytest -q

clean:
	rm -rf models outputs .pytest_cache
