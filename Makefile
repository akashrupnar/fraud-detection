PY ?= python
.PHONY: all data features train replay api test
all: data features train replay
data:      ## simulate 1.8M transactions (~5 s)
	$(PY) src/simulate.py
features:  ## customer + terminal rolling features (~30 s)
	$(PY) src/features.py
train:     ## models, cost-based threshold, figures (~1 min)
	$(PY) src/train.py
replay:    ## stream the test month through the real-time scorer (~1 min)
	$(PY) src/replay.py
api:       ## start the scoring API on http://127.0.0.1:8000/docs
	uvicorn api.main:app --reload
test:
	$(PY) -m pytest -q tests
