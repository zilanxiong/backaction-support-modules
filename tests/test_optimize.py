"""The optimiser on a cheap lossless channel must find the known optimum: at kappa_ba = 0 with
no loss the best state at <n> <= N is the squeezed vacuum with QFI 4 (1 + 2 A), A = N + sqrt(N(N+1)).
"""
import inspect

import numpy as np
import pytest

qs = pytest.importorskip("quantum_sensing")
if "frame" not in inspect.signature(qs.get_state_single_mode_rp).parameters:
    pytest.skip("quantum_sensing without the shear-frame option", allow_module_level=True)

from backaction_qfi.kraus import KrausChannel, precompute_channel
from backaction_qfi.optimize import optimize


@pytest.fixture(scope="module")
def lossless():
    ch = dict(kappa_ba=0.5)
    pairs, E = precompute_channel(30, 40, ch, workers=2)
    return KrausChannel.from_pairs(pairs, E, 30, ch, k_max=40)


def test_squeezed_vacuum_is_the_lossless_optimum(lossless):
    N = 1.5
    A = N + np.sqrt(N * (N + 1))
    res = optimize([lossless], "sqz_vac", 1, N, restarts=2, seed=1, popsize=10, maxiter=150, verbose=False)
    assert res.weighted_qfi == pytest.approx(4 * (1 + 2 * A), rel=5e-3)
    assert res.mean_photon <= N + 1e-3


def test_fock_family_finds_the_largest_allowed_fock_state(lossless):
    res = optimize([lossless], "fock", 1, 2.0, restarts=1, seed=0, popsize=10, maxiter=100)
    assert res.weighted_qfi == pytest.approx(4 * (2 * 2 + 1), rel=1e-6)      # |2>: 8 Var x = 4(2n+1)
