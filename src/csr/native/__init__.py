"""ctypes bridge to the optional C flow-imbalance module (``make native`` builds it).

:func:`flow_imbalance_c` raises :class:`NativeUnavailable` if the library has not
been built; :func:`flow_imbalance` falls back to the NumPy reference in that case.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from csr.features.flow import flow_imbalance_np

LIB_PATH = Path(__file__).with_name("libflow.so")
_lib = None


class NativeUnavailable(RuntimeError):
    pass


def _load():
    global _lib
    if _lib is None:
        if not LIB_PATH.exists():
            raise NativeUnavailable(f"{LIB_PATH.name} not built; run `make native`")
        lib = ctypes.CDLL(str(LIB_PATH))
        dbl = ctypes.POINTER(ctypes.c_double)
        lib.flow_imbalance.argtypes = [dbl, dbl, ctypes.c_size_t, ctypes.c_size_t, dbl]
        lib.flow_imbalance.restype = None
        _lib = lib
    return _lib


def available() -> bool:
    try:
        _load()
    except (NativeUnavailable, OSError):
        return False
    return True


def flow_imbalance_c(buy: np.ndarray, sell: np.ndarray, w: int) -> np.ndarray:
    """C version of :func:`csr.features.flow.flow_imbalance_np` (bit-for-bit equal)."""
    if w < 1:
        raise ValueError("window must be >= 1")
    lib = _load()
    # The C code reads raw memory: hand it contiguous float64 arrays it may not outlive.
    b = np.ascontiguousarray(buy, dtype=np.float64)
    s = np.ascontiguousarray(sell, dtype=np.float64)
    if b.shape != s.shape or b.ndim != 1:
        raise ValueError("buy and sell must be 1-d arrays of the same length")
    out = np.empty_like(b)
    ptr = ctypes.POINTER(ctypes.c_double)
    lib.flow_imbalance(b.ctypes.data_as(ptr), s.ctypes.data_as(ptr), b.size, w,
                       out.ctypes.data_as(ptr))
    return out


def flow_imbalance(buy: np.ndarray, sell: np.ndarray, w: int) -> np.ndarray:
    """C if built, NumPy otherwise; same numbers either way."""
    try:
        return flow_imbalance_c(buy, sell, w)
    except NativeUnavailable:
        return flow_imbalance_np(buy, sell, w)
