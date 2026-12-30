import numpy as np
import pytest
import qutip as qt

from backaction_qfi.ansatz import (squeezed_vacuum, displace_vector, displaced_squeezed_vacuum, sqz_vac_sup,
                                   disp_sqz_sup, fock_sup, bounds, mean_photon, var_x, pad_params)

D = 60


def test_squeezed_vacuum_matches_qutip_convention():
    # qutip exponentiates the truncated generator, the closed form holds the exact coefficients;
    # they agree once the cutoff is comfortably above the state's support
    for r, d in ((0.7, D), (-0.4 + 0.3j, D), (1.2j, 2 * D)):
        ref = (qt.squeeze(d, r) * qt.basis(d, 0)).full().ravel()
        assert abs(np.vdot(ref, squeezed_vacuum(r, d))) > 1 - 1e-9


def test_displaced_squeezed_matches_qutip_convention():
    r, al = 0.5 + 0.2j, 1.0 - 0.7j
    ref = (qt.displace(D, al) * qt.squeeze(D, r) * qt.basis(D, 0)).full().ravel()
    assert np.abs(displace_vector(al, squeezed_vacuum(r, D)) - ref).max() < 1e-6


def test_superpositions_match_package_reconstruction():
    qs = pytest.importorskip("quantum_sensing")
    c, rr, aa = [0.6 + 0.1j, -0.3 + 0.4j], [0.5, -0.3 + 0.2j], [0.8, -0.5j]
    p = np.array([[c[k].real, c[k].imag, rr[k].real, rr[k].imag] for k in range(2)]).ravel()
    ref = qs.reconstruct_sqz_vac(c, rr, D).full().ravel()
    got = sqz_vac_sup(p, 2, D)
    assert abs(abs(np.vdot(ref, got)) - 1) < 1e-10
    p = np.array([[c[k].real, c[k].imag, rr[k].real, rr[k].imag, aa[k].real, aa[k].imag] for k in range(2)]).ravel()
    # the package displaces by a truncated matrix exponential, which is only exact well below the
    # cutoff: reference it at 3D and truncate (our closed form is exact at any cutoff)
    ref = qs.reconstruct_sqz_coh(c, aa, rr, 3 * D).full().ravel()[:D]
    got = disp_sqz_sup(p, 2, D)
    assert abs(abs(np.vdot(ref, got)) / np.linalg.norm(ref) - 1) < 1e-10
    ref = qs.reconstruct_fock_sup([1, 4], c, D).full().ravel()
    got = fock_sup([c[0].real, c[0].imag, 1.2, c[1].real, c[1].imag, 3.8], 2, D)
    assert abs(abs(np.vdot(ref, got)) - 1) < 1e-10


def test_bounds_and_helpers():
    assert len(bounds("disp_sqz", 3, D, 5.0)) == 18
    psi = squeezed_vacuum(np.arcsinh(np.sqrt(5.0)), 200)
    assert mean_photon(psi) == pytest.approx(5.0, rel=1e-6)
    assert 8 * var_x(squeezed_vacuum(-np.arcsinh(np.sqrt(5.0)), 200)) == pytest.approx(87.8178, rel=1e-5)
    assert pad_params([1, 2, 3, 4], "sqz_vac", 1, 2).tolist() == [1, 2, 3, 4, 0, 0, 0, 0]


def test_displaced_squeezed_recurrence_matches_the_matrix_exponential():
    # the matrix-exponential route is referenced at 4D and truncated to 2D (at 2D it is itself
    # 4e-6 off for the strongly displaced case; the recurrence is exact at any cutoff)
    for al, r in ((1.0 - 0.7j, 0.5 + 0.2j), (2.2, -1.4), (0.3j, 1.5j), (1.5, 0.0), (0.0, 1.2 - 0.4j), (-1.1 + 0.4j, 0.05)):
        ref = (displace_vector(al, squeezed_vacuum(r, 4 * D)) if abs(al) > 0 else squeezed_vacuum(r, 4 * D))[: 2 * D]
        got = displaced_squeezed_vacuum(al, r, 2 * D)
        assert abs(np.vdot(ref, got) / np.linalg.norm(ref) - 1) < 1e-10, (al, r)     # phase included
