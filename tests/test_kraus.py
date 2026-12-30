"""The precomputed Kraus channel must reproduce the package's shear-frame QFI (the thing the
optimiser is built on), including the derivative identity and the analytic phase-noise route.
Small spaces keep it to ~1-2 min on CPU.  Needs a quantum_sensing with frame="shear".
"""
import inspect

import numpy as np
import pytest
import qutip as qt

qs = pytest.importorskip("quantum_sensing")
if "frame" not in inspect.signature(qs.get_state_single_mode_rp).parameters:
    pytest.skip("quantum_sensing without the shear-frame option", allow_module_level=True)

from backaction_qfi.kraus import (KrausChannel, precompute_channel, apply_pairs, trace_deficits,
                                  dephase, qfi_generator, x_operator, derivative_factor)
from backaction_qfi.ansatz import squeezed_vacuum, mean_photon
from backaction_qfi.gaussian import gaussian_qfi, squeezed_gaussian, coherent_gaussian

D_IN, N_OUT = 20, 64
TIGHT = dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)


def _probes():
    coh = np.array(qt.coherent(D_IN, np.sqrt(2.0)).full()).ravel()
    sq = squeezed_vacuum(-0.6, D_IN)
    fock = np.zeros(D_IN, complex); fock[3] = 1.0
    cat = np.array((qt.coherent(D_IN, 1.5) + qt.coherent(D_IN, -1.5)).unit().full()).ravel()
    return {"coherent": coh, "squeezed": sq, "fock3": fock, "cat": cat}


def _package_qfi(psi, **ch):
    return qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_a",
                            rho=qt.Qobj(psi), N_basis=N_OUT, frame="shear", solver_options=TIGHT, **ch)


@pytest.fixture(scope="module")
def channel():
    ch = dict(kappa_ba=2.0, eta_ch=0.95, eta_out=0.9)
    pairs, E = precompute_channel(D_IN, N_OUT, ch, workers=2)
    return ch, pairs, E, KrausChannel.from_pairs(pairs, E, D_IN, ch, k_max=400, tail=1e-8)


def test_output_cutoff_holds_every_basis_state(channel):
    _, pairs, E, _ = channel
    assert trace_deficits(pairs, E).max() < 1e-8


def test_kraus_compression_reproduces_the_stored_channel(channel):
    _, pairs, E, kc = channel
    for psi in _probes().values():
        assert np.abs(kc.output(psi) - apply_pairs(pairs, E, psi)).max() < 1e-8     # tail 1e-8 in the fixture
    assert kc.r < 200                                            # rank well below k_max (kappa 2: ~50)


@pytest.mark.parametrize("name", ["coherent", "squeezed", "fock3", "cat"])
def test_kraus_qfi_matches_the_package(channel, name):
    ch, _, _, kc = channel
    psi = _probes()[name]
    assert kc.qfi(psi) == pytest.approx(_package_qfi(psi, **ch), rel=2e-6)


def test_gaussian_closed_forms(channel):
    ch, _, _, kc = channel
    assert kc.qfi(_probes()["coherent"]) == pytest.approx(gaussian_qfi(coherent_gaussian(np.sqrt(2.0)), **ch), rel=1e-6)
    # the 20-level squeezed probe is slightly truncated (tail ~1e-5), the Gaussian formula is not
    assert kc.qfi(_probes()["squeezed"]) == pytest.approx(gaussian_qfi(squeezed_gaussian(0.6, 0.0), **ch), rel=3e-5)


def test_analytic_input_phase_noise_matches_the_package(channel):
    ch, _, _, kc = channel
    for name in ("cat", "fock3", "squeezed"):
        psi = _probes()[name]
        assert kc.qfi(psi, pn_in=0.25) == pytest.approx(_package_qfi(psi, pn_in=0.25, **ch), rel=2e-6)
    # the quadrature reproduces the dephasing stage itself
    rho = np.outer(_probes()["cat"], _probes()["cat"].conj())
    W = kc.output_factor(_probes()["cat"], pn_in=0.25)
    rho_direct = sum(Kk @ dephase(rho, 0.25) @ Kk.conj().T for Kk in kc.K)
    assert np.abs(W @ W.conj().T - rho_direct).max() < 1e-9


def test_qfi_generator_on_a_pure_state_is_four_times_the_variance():
    n = 40; x = x_operator(n)
    psi = np.array(qt.coherent(n, 1.0 + 0.5j).full()).ravel()
    W = psi[:, None]
    var = np.vdot(psi, x @ x @ psi).real - np.vdot(psi, x @ psi).real ** 2
    assert qfi_generator(W, x) == pytest.approx(4 * var, rel=1e-10)


def test_derivative_factor_limits():
    assert derivative_factor(1.0, 1.0) == pytest.approx(np.sqrt(2.0))
    assert derivative_factor(0.95, 1.0) == pytest.approx(np.sqrt(2.0) * 2 * (1 - np.sqrt(0.95)) / np.log(1 / 0.95))


def test_lossless_channel_qfi_is_eight_var_x():
    ch = dict(kappa_ba=3.0)
    pairs, E = precompute_channel(12, 48, ch, workers=2)
    kc = KrausChannel.from_pairs(pairs, E, 12, ch, k_max=60, tail=1e-10)
    psi = np.zeros(12, complex); psi[2] = 1.0
    assert kc.qfi(psi) == pytest.approx(8 * 2.5, rel=1e-7)        # Fock |2>: Var x = 5/2
    assert mean_photon(psi) == 2.0


def test_batched_qfi_matches_the_loop(channel):
    _, _, _, kc = channel
    Psi = np.array(list(_probes().values()))
    for pn in (0.0, 0.25):
        loop = np.array([kc.qfi(psi, pn) for psi in Psi])
        assert np.allclose(kc.qfi_batch(Psi, pn), loop, rtol=1e-10)
        assert np.allclose(kc.qfi_batch(Psi, pn, chunk=1), loop, rtol=1e-10)
