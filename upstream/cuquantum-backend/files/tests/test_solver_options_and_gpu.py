"""solver_options pass-through, zero-padding of the input state, and the optional GPU backend.

CPU part: ~1 min. The GPU test runs only where qutip-cuquantum is installed.
"""
import numpy as np
import pytest
import qutip as qt

import quantum_sensing as qs

TIGHT = dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)
KAPPA_31HZ = 0.949          # kappa_ba at 31.6 Hz for current LIGO


def _squeezed(N, nbar=5.0):
    return (qt.squeeze(N, -np.arcsinh(np.sqrt(nbar))) * qt.fock(N, 0)).unit()


def _qfi(psi, N, **ch):
    return qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_a",
                            rho=psi, N_basis=N, **ch)


def test_solver_options_reach_mesolve():
    # Lossless coherent state: QFI = 4 exactly. The central difference needs tight tolerances;
    # QuTiP's defaults give ~4.009, the tight options 4.000 to 1e-8.
    psi = qt.coherent(120, np.sqrt(5.0))
    loose = _qfi(psi, 120, kappa_ba=KAPPA_31HZ)
    tight = _qfi(psi, 120, kappa_ba=KAPPA_31HZ, solver_options=TIGHT)
    assert tight == pytest.approx(4.0, rel=1e-7)
    assert abs(loose - 4.0) > 10 * abs(tight - 4.0)


def test_input_state_is_zero_padded_to_N_basis():
    # A Fock state is exact at any cutoff, so |5> built at 60 levels and run at N_basis=160 must
    # give the same result as |5> built at 160 levels; a state larger than N_basis is an error.
    a = _qfi(qt.fock(60, 5), 160, kappa_ba=KAPPA_31HZ, eta_ch=0.95, solver_options=TIGHT)
    b = _qfi(qt.fock(160, 5), 160, kappa_ba=KAPPA_31HZ, eta_ch=0.95, solver_options=TIGHT)
    assert a == pytest.approx(b, rel=1e-10)
    with pytest.raises(ValueError):
        _qfi(qt.fock(160, 5), 120, kappa_ba=KAPPA_31HZ)


def test_strong_backaction_needs_the_step_budget():
    # kappa ~ 9.5 (10 Hz): with the default nsteps=2500 the solve aborts; the option fixes it.
    psi = qt.coherent(300, np.sqrt(5.0))
    assert _qfi(psi, 300, kappa_ba=9.53, solver_options=dict(TIGHT, rtol=1e-8)) == pytest.approx(4.0, rel=1e-4)


def test_gpu_backend_matches_cpu():
    pytest.importorskip("qutip_cuquantum")
    psi = _squeezed(200)
    cat = (qt.coherent(200, 2.0) + qt.coherent(200, -2.0)).unit()
    ref = {"sq": _qfi(psi, 200, kappa_ba=KAPPA_31HZ, eta_ch=0.95, solver_options=TIGHT),
           "cat": _qfi(cat, 200, kappa_ba=KAPPA_31HZ, eta_ch=0.95, pn_in=0.2, solver_options=TIGHT)}
    qs.use_cuquantum()
    try:
        assert _qfi(psi, 200, kappa_ba=KAPPA_31HZ, eta_ch=0.95, solver_options=TIGHT) == pytest.approx(ref["sq"], rel=1e-7)
        assert _qfi(cat, 200, kappa_ba=KAPPA_31HZ, eta_ch=0.95, pn_in=0.2, solver_options=TIGHT) == pytest.approx(ref["cat"], rel=1e-7)
    finally:
        qs.use_cuquantum(False)
