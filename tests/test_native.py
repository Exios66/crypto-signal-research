"""Optional C module: must match the NumPy reference exactly (``make native`` first)."""

import shutil
import subprocess

import numpy as np
import pytest

from csr import native
from csr.config import REPO_ROOT
from csr.features.flow import flow_imbalance_np


@pytest.fixture(scope="module", autouse=True)
def built():
    if not native.LIB_PATH.exists():
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if cc is None:
            pytest.skip("no C compiler")
        subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", str(native.LIB_PATH),
                        str(REPO_ROOT / "src/csr/native/flow.c")], check=True)
    if not native.available():
        pytest.skip("C module could not be loaded")


@pytest.mark.parametrize("w", [1, 5, 30, 60])
def test_c_matches_numpy_exactly(w):
    rng = np.random.default_rng(w)
    n = 20_000
    active = rng.random(n) < 0.3          # most seconds have no trades, like real bars
    buy = np.where(active, rng.lognormal(-3, 1.5, n), 0.0) * (rng.random(n) < 0.5)
    sell = np.where(active, rng.lognormal(-3, 1.5, n), 0.0) * (rng.random(n) < 0.5)
    c = native.flow_imbalance_c(buy, sell, w)
    ref = flow_imbalance_np(buy, sell, w)
    assert np.array_equal(c, ref)                       # bit for bit
    assert np.all(c[(buy == 0) & (sell == 0) & (w == 1)] == 0)


def test_hand_example():
    buy = np.array([1.0, 0.0, 3.0, 0.0])
    sell = np.array([1.0, 2.0, 0.0, 0.0])
    assert native.flow_imbalance_c(buy, sell, 2).tolist() == [0.0, -0.5, 0.2, 1.0]


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        native.flow_imbalance_c(np.zeros(3), np.zeros(4), 2)
    with pytest.raises(ValueError):
        native.flow_imbalance_c(np.zeros(3), np.zeros(3), 0)
