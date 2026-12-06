"""Pre-registered features. Every feature on row ``ts`` uses only bars stamped <= ts."""

from csr.features.basis import basis_features
from csr.features.flow import flow_col, flow_imbalance
from csr.features.reversal import large_trade_reversal

__all__ = ["basis_features", "flow_col", "flow_imbalance", "large_trade_reversal",
           "registered_sign"]

# (feature family, market) -> pre-registered sign of its relation to forward returns.
#   H1 flow:      + on both markets (continuation)
#   H2 basis:     - on futures returns (a rich future cheapens toward spot)
#   H3 large_rev: - on both markets (reversal)
#   H4 basis:     + on spot returns (futures lead spot). Added after exploring development
#                 days and before the plan was frozen; tested on the holdout like the rest.
REGISTERED_SIGN = {
    ("flow", "spot"): +1.0, ("flow", "futures"): +1.0,
    ("basis_z", "futures"): -1.0, ("basis_z", "spot"): +1.0,
    ("large_rev", "spot"): -1.0, ("large_rev", "futures"): -1.0,
}
HYPOTHESIS = {("flow", "spot"): "H1", ("flow", "futures"): "H1", ("basis_z", "futures"): "H2",
              ("large_rev", "spot"): "H3", ("large_rev", "futures"): "H3", ("basis_z", "spot"): "H4"}


def family(feature: str) -> str:
    return "flow" if feature.startswith("flow_") else feature


def registered_sign(feature: str, market: str) -> float | None:
    """The pre-registered sign of ``feature`` on ``market`` returns, or None if none was registered."""
    return REGISTERED_SIGN.get((family(feature), market))


def hypothesis(feature: str, market: str) -> str | None:
    return HYPOTHESIS.get((family(feature), market))
