# One command rebuilds every number from raw downloads:  make all
# Data lives under $(QDATA_ROOT) (default ~/quant-data), never in this repo.

PY := uv run python
QDATA_ROOT ?= $(HOME)/quant-data
export QDATA_ROOT

.PHONY: all setup data features costs eval search robustness report test lint native bench \
        clean-derived holdout

# Steps depend on each other's outputs, so `all` runs them in order even under make -j.
all:
	$(MAKE) data
	$(MAKE) features
	$(MAKE) eval
	$(MAKE) search
	$(MAKE) robustness
	$(MAKE) report

setup:            ## install Python 3.12 environment and dependencies
	uv sync

data:             ## download + verify checksums, convert to Parquet, data-quality report
	$(PY) -m csr.pipeline data

features:         ## 1-second bars, labels and features for development days
	$(PY) -m csr.pipeline features

costs:            ## half-spread estimates on development days -> results/half_spread.csv
	$(PY) -m csr.pipeline costs

eval:             ## walk-forward predictions + IC tables on development days -> results/
	$(PY) -m csr.pipeline eval $(EVAL_ARGS)

search:           ## cost-aware strategy search, variant log, deflated Sharpe -> results/
	$(PY) -m csr.pipeline search

robustness:       ## volatility terciles, BTC/ETH, spot/futures, bid-ask bounce -> results/
	$(PY) -m csr.pipeline robustness

report:           ## figures -> site/figures/
	$(PY) -m csr.pipeline report

test:
	uv run pytest

lint:
	uv run ruff check src tests

CC ?= cc
native:           ## build the optional C flow-imbalance module (src/csr/native/libflow.so)
	$(CC) -O2 -Wall -Wextra -shared -fPIC -o src/csr/native/libflow.so src/csr/native/flow.c

bench: native     ## benchmark C against NumPy and polars on 40 days of 1-second bars
	$(PY) scripts/bench_flow.py

clean-derived:    ## delete derived features (raw downloads and Parquet are kept)
	rm -rf "$(QDATA_ROOT)/derived"

# Session 13 only, once: requires git tag prereg-v1. Never tune on what this prints.
# Trains on every earlier day, tests on the 20 holdout days, trades only the frozen
# best development variant (results/dev_dsr.json).
holdout:
	CSR_OPEN_HOLDOUT=1 $(PY) -m csr.pipeline data --segment holdout
	CSR_OPEN_HOLDOUT=1 $(PY) -m csr.pipeline features --segment holdout
	CSR_OPEN_HOLDOUT=1 $(PY) -m csr.pipeline eval --segment holdout
	CSR_OPEN_HOLDOUT=1 $(PY) -m csr.pipeline search --segment holdout
	$(PY) -m csr.pipeline report
