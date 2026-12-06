# One command rebuilds every number from raw downloads:  make all
# Data lives under $(QDATA_ROOT) (default ~/quant-data), never in this repository.

PY := uv run python -m csr.pipeline
QDATA_ROOT ?= $(HOME)/quant-data
export QDATA_ROOT

# Each step reads the previous step's output: never run them in parallel.
.NOTPARALLEL:
.PHONY: all setup data spreads features eval search report holdout check test lint clean-derived help

all: data spreads features eval search report  ## the whole development-day study

help:             ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup:            ## Python 3.12 environment with pinned dependencies (uv.lock)
	uv sync --locked

data:             ## download + verify development days, convert to Parquet, quality report
	$(PY) data

spreads:          ## half-spread estimates on development days
	$(PY) spreads

features:         ## 1-second bars, labels and features
	$(PY) features

eval:             ## walk-forward predictions, IC tables, volatility cut
	$(PY) eval

search:           ## pre-registered 60-variant strategy grid + deflated Sharpe
	$(PY) search

report:           ## figures + results/summary.md
	$(PY) report

# Once, after `git tag prereg-v1` is pushed. Never tune anything on what it prints.
holdout:          ## the single holdout run (requires tag prereg-v1)
	CSR_OPEN_HOLDOUT=1 $(PY) data --segment holdout
	CSR_OPEN_HOLDOUT=1 $(PY) holdout

check: lint test  ## everything that must pass before a commit

test:             ## test suite (synthetic data only, ~20 s)
	uv run pytest

lint:             ## ruff
	uv run ruff check src tests

clean-derived:    ## delete derived features and predictions (raw zips and Parquet are kept)
	rm -rf "$(QDATA_ROOT)/derived"
