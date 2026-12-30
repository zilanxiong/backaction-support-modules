"""State families of the group's paper, as NumPy vectors in a d-level Fock space.

Same conventions as ``quantum_sensing.states.reconstruct_*`` (QuTiP's squeeze/displace):
    S(r) = exp( (r^* a^2 - r a^dag^2) / 2 ),   D(alpha) = exp(alpha a^dag - alpha^* a).

Parameter vectors (real) per family, ``nsup`` components each:
    fock      : (c_re, c_im, k)                      k continuous in the global search, rounded here
    sqz_vac   : (c_re, c_im, r_re, r_im)
    disp_sqz  : (c_re, c_im, r_re, r_im, a_re, a_im)
with bounds as in the paper: c in [-1, 1], |r| parts in [-r_max, r_max], r_max = max(asinh(2 N), 2),
alpha parts in [-sqrt(N), sqrt(N)], k in [0, d - 1].  The superposition is normalised.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln

FAMILIES = {"fock": 3, "sqz_vac": 4, "disp_sqz": 6}


def _a(d):
    return np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)


def squeezed_vacuum(r, d):
    """S(r)|0> in closed form: c_{2m} = (-e^{i phi} tanh|r|)^m sqrt((2m)!) / (2^m m!) / sqrt(cosh|r|)."""
    psi = np.zeros(d, dtype=complex)
    rr = abs(r)
    if rr < 1e-12:
        psi[0] = 1.0
        return psi
    phase = r / rr
    m = np.arange((d + 1) // 2)
    logmag = m * np.log(np.tanh(rr)) + 0.5 * gammaln(2 * m + 1) - m * np.log(2.0) - gammaln(m + 1)
    psi[2 * m] = (-phase) ** m * np.exp(logmag) / np.sqrt(np.cosh(rr))
    return psi


def displace_vector(alpha, psi):
    """D(alpha) psi by the matrix exponential (d x d; fine for d ~ 100, ~2 ms)."""
    if abs(alpha) < 1e-12:
        return psi
    d = psi.shape[0]
    a = _a(d)
    return expm(alpha * a.conj().T - np.conj(alpha) * a) @ psi


def displaced_squeezed_vacuum(alpha, r, d):
    """D(alpha) S(r)|0> in closed form (microseconds, no matrix exponential).

    The state is annihilated by b = mu a + nu a^dag with mu = cosh|r|, nu = e^{i phi} sinh|r|
    (r = |r| e^{i phi}), with eigenvalue beta = mu alpha + nu alpha^*, which gives the three-term
    recurrence  mu sqrt(n+1) c_{n+1} + nu sqrt(n) c_{n-1} = beta c_n.  It is the Hermite recurrence
    in disguise (c_n ∝ (nu/2mu)^{n/2} H_n(beta / sqrt(2 mu nu)) / sqrt(n!)), whose forward
    recursion is stable.  Normalised after truncation.
    """
    rr = abs(r)
    mu = np.cosh(rr)
    phase = (r / rr) if rr > 1e-14 else 1.0
    nu = phase * np.sinh(rr)
    beta = mu * alpha + nu * np.conj(alpha)
    c = np.zeros(d, dtype=complex)
    # <0|D(alpha)S(r)|0>: carries the component's phase, which matters inside a superposition
    c[0] = np.exp(-0.5 * abs(alpha) ** 2 - 0.5 * np.conj(alpha) ** 2 * phase * np.tanh(rr)) / np.sqrt(mu)
    if d > 1:
        c[1] = beta * c[0] / mu
    sq = np.sqrt(np.arange(d))
    for n in range(1, d - 1):
        c[n + 1] = (beta * c[n] - nu * sq[n] * c[n - 1]) / (mu * sq[n + 1])
    return _unit(c)


def fock_sup(params, nsup, d):
    p = np.asarray(params, dtype=float).reshape(nsup, 3)
    psi = np.zeros(d, dtype=complex)
    for c_re, c_im, k in p:
        k = int(np.clip(np.rint(k), 0, d - 1))
        psi[k] += c_re + 1j * c_im
    return _unit(psi)


def sqz_vac_sup(params, nsup, d):
    p = np.asarray(params, dtype=float).reshape(nsup, 4)
    psi = np.zeros(d, dtype=complex)
    for c_re, c_im, r_re, r_im in p:
        c = c_re + 1j * c_im
        if abs(c) < 1e-14:
            continue
        psi += c * squeezed_vacuum(r_re + 1j * r_im, d)
    return _unit(psi)


def disp_sqz_sup(params, nsup, d):
    p = np.asarray(params, dtype=float).reshape(nsup, 6)
    psi = np.zeros(d, dtype=complex)
    for c_re, c_im, r_re, r_im, a_re, a_im in p:
        c = c_re + 1j * c_im
        if abs(c) < 1e-14:
            continue
        psi += c * displaced_squeezed_vacuum(a_re + 1j * a_im, r_re + 1j * r_im, d)
    return _unit(psi)


_BUILD = {"fock": fock_sup, "sqz_vac": sqz_vac_sup, "disp_sqz": disp_sqz_sup}


def build_state(family, params, nsup, d):
    return _BUILD[family](params, nsup, d)


def _unit(psi):
    n = np.linalg.norm(psi)
    if n < 1e-300:
        raise ValueError("zero-norm state")
    return psi / n


def bounds(family, nsup, d, n_target):
    r_max = max(np.arcsinh(2.0 * n_target), 2.0)
    a_max = np.sqrt(n_target)
    per = {"fock": [(-1, 1), (-1, 1), (0, d - 1)],
           "sqz_vac": [(-1, 1), (-1, 1), (-r_max, r_max), (-r_max, r_max)],
           "disp_sqz": [(-1, 1), (-1, 1), (-r_max, r_max), (-r_max, r_max), (-a_max, a_max), (-a_max, a_max)]}[family]
    return per * nsup


def mean_photon(psi):
    n = np.arange(psi.shape[0])
    return float(np.sum(n * np.abs(psi) ** 2))


def var_x(psi):
    d = psi.shape[0]
    a = _a(d); x = (a + a.conj().T) / np.sqrt(2)
    m1 = np.vdot(psi, x @ psi).real
    return float(np.vdot(psi, x @ (x @ psi)).real - m1 ** 2)


def pad_params(params, family, nsup_from, nsup_to):
    """Warm start: zero-pad a solution with nsup_from components to nsup_to (paper's 'padded')."""
    k = FAMILIES[family]
    p = np.zeros(k * nsup_to); p[: k * nsup_from] = np.asarray(params)[: k * nsup_from]
    return p
