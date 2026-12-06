# One command rebuilds every number from raw downloads:  make all
# Data lives under $(QDATA_ROOT) (default ~/quant-data), never in this repo.

PY := uv run python
QDATA_ROOT ?= $(HOME)/quant-data
export QDATA_ROOT

.PHONY: all setup data features eval report test lint clean-derived holdout

all: data features eval report

setup:            ## install Python 3.12 environment and dependencies
	uv sync

data:             ## download + verify checksums, convert to Parquet, data-quality report
	$(PY) -m csr.pipeline data

features:         ## 1-second bars, labels and features for development days
	$(PY) -m csr.pipeline features

eval:             ## walk-forward IC tables on development days -> results/
	$(PY) -m csr.pipeline eval

report:           ## figures -> site/figures/
	$(PY) -m csr.pipeline report

test:
	uv run pytest

lint:
	uv run ruff check src tests

clean-derived:    ## delete derived features (raw downloads and Parquet are kept)
	rm -rf "$(QDATA_ROOT)/derived"

# Session 13 only, once: requires git tag prereg-v1. Never tune on what this prints.
holdout:
	CSR_OPEN_HOLDOUT=1 $(PY) -m csr.pipeline features --segment holdout
	CSR_OPEN_HOLDOUT=1 $(PY) -m csr.pipeline eval --segment holdout
