PY ?= python
CLUB ?= Arsenal
BUDGET ?= 80m

.PHONY: install data match value scout demo test clean

install:
	$(PY) -m pip install -r requirements.txt

data:  ## download the Transfermarkt dataset into data/raw
	$(PY) -c "from common.data import download; download()"

match:  ## project 1: train + evaluate the match outcome predictor
	$(PY) -m match_predictor.train

value:  ## project 2: train the value model, then list over/undervalued players
	$(PY) -m player_value.train
	$(PY) -m player_value.analyze

scout:  ## project 3: scouting report, e.g. make scout CLUB="Man Utd" BUDGET=120m
	$(PY) -m scout --club "$(CLUB)" --budget $(BUDGET)

demo:  ## run everything offline on synthetic data
	$(PY) -m match_predictor.train --synthetic
	$(PY) -m player_value.train --synthetic
	$(PY) -m player_value.analyze --synthetic
	$(PY) -m scout --club Ashbridge --budget 40m --synthetic

test:
	$(PY) -m pytest -q

clean:
	rm -rf models outputs .pytest_cache
