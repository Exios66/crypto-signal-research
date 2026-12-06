"""Pre-registered features. Every feature on row ``ts`` uses only bars stamped <= ts."""

from csr.features.basis import basis_features
from csr.features.flow import flow_col, flow_imbalance
from csr.features.reversal import large_trade_reversal

__all__ = ["basis_features", "flow_col", "flow_imbalance", "large_trade_reversal"]

# Feature name -> pre-registered expected sign of its relation to forward returns.
EXPECTED_SIGN = {"flow": +1.0, "basis_z": -1.0, "large_rev": -1.0}


def expected_sign(feature: str) -> float:
    return EXPECTED_SIGN["flow"] if feature.startswith("flow_") else EXPECTED_SIGN[feature]
