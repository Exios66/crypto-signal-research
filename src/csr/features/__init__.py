"""Pre-registered features. Every feature on row ``ts`` uses only bars stamped <= ts."""

from csr.features.basis import basis_features
from csr.features.flow import flow_col, flow_imbalance
from csr.features.reversal import large_trade_reversal

__all__ = ["basis_features", "flow_col", "flow_imbalance", "large_trade_reversal",
           "registered_sign"]

# Feature -> pre-registered sign of its relation to forward returns, and the markets
# the sign was registered for. H2 is registered on futures returns only (a rich future
# cheapens toward spot); on spot the basis enters the ridge model, which fits its own sign.
EXPECTED_SIGN = {"flow": +1.0, "basis_z": -1.0, "large_rev": -1.0}
SIGN_MARKETS = {"flow": {"spot", "futures"}, "basis_z": {"futures"}, "large_rev": {"spot", "futures"}}


def _family(feature: str) -> str:
    return "flow" if feature.startswith("flow_") else feature


def registered_sign(feature: str, market: str) -> float | None:
    """The pre-registered sign of ``feature`` on ``market`` returns, or None if none was registered."""
    fam = _family(feature)
    return EXPECTED_SIGN[fam] if market in SIGN_MARKETS[fam] else None
