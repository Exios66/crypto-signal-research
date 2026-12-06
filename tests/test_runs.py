import numpy as np
import pytest

from csr.runs import BudgetExceeded, log_run, n_variants, sharpe_variance, variant_key


def test_budget_counts_distinct_variants(tmp_path):
    path = tmp_path / "runs.csv"
    for i in range(3):
        log_run({"segment": "dev", "variant": variant_key("sign", "flow_5s", 5, i, "spot", "BTCUSDT"),
                 "sharpe_daily": 0.1 * i}, path, budget=3)
    # re-running an existing variant is allowed and does not count twice
    log_run({"segment": "dev", "variant": variant_key("sign", "flow_5s", 5, 0, "spot", "BTCUSDT"),
             "sharpe_daily": 0.05}, path, budget=3)
    assert n_variants(path) == 3
    with pytest.raises(BudgetExceeded):
        log_run({"segment": "dev", "variant": "new"}, path, budget=3)
    # latest Sharpe per variant: 0.05 (overwritten), 0.1, 0.2
    assert sharpe_variance(path) == pytest.approx(np.var([0.05, 0.1, 0.2], ddof=1))


def test_nearby_thresholds_are_distinct_variants():
    a = variant_key("ridge", "all", 30, 0.0001234561, "spot", "BTCUSDT")
    b = variant_key("ridge", "all", 30, 0.0001234569, "spot", "BTCUSDT")
    assert a != b
    assert variant_key("ridge", "all", 30, 0.99, "spot", "BTCUSDT").count("thr=0.99|") == 1
