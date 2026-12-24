"""get_state_single_mode_rp(frame="shear"): the radiation-pressure channel integrated in the
frame moving with the shear. Checks: agreement with the lab frame where the lab frame converges,
the lossless closed form 8 Var(x) at kappa_ba ~ 10, a Gaussian closed form with output loss at
kappa_ba ~ 10, the epsilon_p (non-commuting) signal, dephasing/quadrature-noise terms, and that
~200 levels suffice at large kappa_ba. CPU, ~2 min.
"""
import numpy as np
import pytest
import qutip as qt

import quantum_sensing as qs

TIGHT = dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)


def _probe(name, N, nbar=5.0):
    if name == "coherent":
        return qt.coherent(N, np.sqrt(nbar))
    if name == "squeezed":
        return (qt.squeeze(N, -np.arcsinh(np.sqrt(nbar))) * qt.fock(N, 0)).unit()
    if name == "cat":
        return (qt.coherent(N, 2.24) + qt.coherent(N, -2.24)).unit()
    if name == "fock":
        return qt.fock(N, int(nbar))
    raise ValueError(name)


def _var_x(psi):
    a = qt.destroy(psi.shape[0]); x = (a + a.dag()) / np.sqrt(2)
    return float(np.real(qt.expect(x * x, psi) - qt.expect(x, psi) ** 2))


def _qfi(psi, N, param="epsilon_a", **ch):
    return qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type=param,
                            rho=psi, N_basis=N, solver_options=TIGHT, **ch)


@pytest.mark.parametrize("probe, channel", [
    ("squeezed", dict(eta_ch=0.95)),
    ("cat", dict(eta_ch=0.95, pn_in=0.2)),
    ("fock", dict(eta_in=0.95, pn_in=0.2, eta_ch=0.99, eta_out=0.9)),
    ("coherent", dict(eta_in=0.9, eta_out=0.9, pn_ch=0.1)),
    ("coherent", dict(eta_ch=0.95, sigma_a=0.05, sigma_p=0.05, pn_out=0.1)),
])
def test_shear_frame_matches_lab_frame_where_the_lab_frame_converges(probe, channel):
    # same 160-level probe in both frames; the lab frame needs ~320 levels to converge at
    # kappa ~ 1 (the squeezed probe reads 35.9439 at 160, 35.9524 at 320 and 480), the shear
    # frame is converged at 160 (35.952440 at 160, 220 and 300)
    psi = _probe(probe, 160)
    lab = _qfi(psi, 320, kappa_ba=0.949, frame="lab", **channel)
    shear = _qfi(psi, 160, kappa_ba=0.949, frame="shear", **channel)
    assert shear == pytest.approx(lab, rel=2e-6)


def test_lossless_qfi_is_eight_var_x_at_large_kappa():
    for probe in ("squeezed", "cat", "fock"):
        psi = _probe(probe, 200)
        assert _qfi(psi, 200, kappa_ba=9.53, frame="shear") == pytest.approx(8 * _var_x(psi), rel=1e-7)


def test_gaussian_closed_form_with_output_loss_at_large_kappa():
    # coherent probe, loss eta after the shear: F = 4 eta / (1 + eta (1 - eta) kappa^2)
    eta, kappa = 0.95, 9.53
    psi = _probe("coherent", 160)
    assert _qfi(psi, 160, kappa_ba=kappa, eta_out=eta, frame="shear") == pytest.approx(
        4 * eta / (1 + eta * (1 - eta) * kappa ** 2), rel=1e-6)


def test_epsilon_p_signal_does_not_commute_with_the_shear():
    # generator accumulated over the stage: sqrt(2) (p - kappa x / 2); coherent probe -> 4 (1 + kappa^2/4)
    # In the shear frame epsilon_p enters through a time-dependent coefficient; the central
    # difference then needs a tighter solver tolerance than for epsilon_a (rtol 1e-10 leaves
    # a 4e-5 error, 1e-12 a 4e-7 one). The frame is cheap enough that this costs nothing.
    kappa = 2.0
    psi = _probe("coherent", 200)
    expected = 4 * (1 + kappa ** 2 / 4)
    tighter = dict(atol=1e-14, rtol=1e-12, nsteps=10_000_000)
    F = qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_p", rho=psi, N_basis=200,
                         solver_options=tighter, kappa_ba=kappa, frame="shear")
    assert F == pytest.approx(expected, rel=1e-6)
    assert _qfi(psi, 300, kappa_ba=kappa, param="epsilon_p", frame="lab") == pytest.approx(expected, rel=1e-6)


def test_two_hundred_levels_suffice_at_large_kappa():
    psi160, psi220 = _probe("squeezed", 160), _probe("squeezed", 220)
    a = _qfi(psi160, 160, kappa_ba=9.53, eta_ch=0.95, frame="shear")
    b = _qfi(psi220, 220, kappa_ba=9.53, eta_ch=0.95, frame="shear")
    assert a == pytest.approx(b, rel=1e-5)
    assert a == pytest.approx(2.40, rel=2e-2)          # the converged 10 Hz value found by the lab-frame ladder


def test_shear_unitary_returns_to_the_lab_state_at_small_kappa():
    psi = _probe("cat", 160)
    lab = qs.get_state_single_mode_rp(rho=psi, N_basis=160, kappa_ba=0.3, eta_ch=0.95, solver_options=TIGHT)
    fr = qs.get_state_single_mode_rp(rho=psi, N_basis=160, kappa_ba=0.3, eta_ch=0.95, solver_options=TIGHT, frame="shear")
    U = qs.shear_unitary(0.3, 160)
    assert (U * fr * U.dag() - lab).norm() < 1e-7
