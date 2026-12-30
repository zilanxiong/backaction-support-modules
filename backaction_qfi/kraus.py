"""Precomputed (Kraus) form of the package's radiation-pressure channel, for optimisation.

The channel ``quantum_sensing.get_state_single_mode_rp`` is linear in the input state and
does not depend on it, so for fixed channel parameters it is determined by its action on
the basis operators |i><j| of a d_in-level input space.  ``precompute_channel`` pushes each
of them through the package once (shear frame, ~200 output levels at any kappa_ba) and
``kraus_from_pairs`` compresses the result into Kraus operators K_k,
rho_out = sum_k K_k rho_in K_k^dag.  After that, applying the channel to a candidate state
costs matrix-vector products instead of a master-equation solve.

The signal derivative needs no second channel: the epsilon_a term generates a displacement
that commutes with the shear, and loss only rescales displacements, so

    d rho_out / d epsilon_a = -i g [x, rho_out],   g = sqrt(2 eta_out) * beta(eta_ch),
    beta(eta) = 2 (1 - sqrt(eta)) / ln(1/eta)      (concurrent loss shrinks the displacement)

and the QFI follows from rho_out alone (``qfi_generator``).  This holds for input loss,
input phase noise, concurrent channel loss, output loss and any kappa_ba; it does not hold
for channel/output phase noise or a detuning, which ``precompute_channel`` therefore rejects.

Input phase noise can either be part of the precomputed channel (exact, but it raises the
Kraus rank a lot) or, the default route for optimisation, be applied analytically to the
candidate state at evaluation time as a Gaussian average over phase rotations
(``KrausChannel.qfi(psi, pn_in=...)``), which is what the package's dephasing stage is.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

# The channel map involves no finite difference (the derivative is analytic), so it needs less
# than calculate_qfi's 1e-10: rtol 1e-8 reproduces the rtol 1e-10 map to ~1e-9 in the QFI and is
# ~1.7x faster at kappa_ba ~ 10.  The precompute script still checks against the package at 1e-10.
SOLVER_DEFAULT = dict(atol=1e-10, rtol=1e-8, nsteps=1_000_000)
_ALLOWED = {"kappa_ba", "eta_in", "eta_ch", "eta_out", "pn_in", "t_final"}


# ----------------------------------------------------------------------------- operators

def destroy(n):
    return np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)


def x_operator(n):
    a = destroy(n)
    return (a + a.conj().T) / np.sqrt(2)


def beta_concurrent(eta_ch):
    """Displacement factor of a signal applied concurrently with loss eta_ch over unit time."""
    if eta_ch >= 1.0:
        return 1.0
    return 2.0 * (1.0 - np.sqrt(eta_ch)) / np.log(1.0 / eta_ch)


def derivative_factor(eta_ch=1.0, eta_out=1.0):
    """g in d rho_out / d epsilon_a = -i g [x, rho_out]."""
    return float(np.sqrt(2.0 * eta_out) * beta_concurrent(eta_ch))


# ----------------------------------------------------------------------------- precompute

def _check_channel(channel):
    bad = set(channel) - _ALLOWED
    if bad:
        raise ValueError(f"channel parameters {sorted(bad)} are not supported by the Kraus route "
                         f"(the derivative identity needs the signal to commute with everything after it)")


def _init_worker():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _solve_pair(args):
    i, j, d_in, n_out, channel, opts = args
    import qutip as qt
    import quantum_sensing as qs
    op = np.zeros((d_in, d_in), dtype=complex); op[i, j] = 1.0
    out = qs.get_state_single_mode_rp(rho=qt.Qobj(op), N_basis=n_out, frame="shear",
                                      solver_options=opts, **channel)
    return i, j, out.full()


def precompute_channel(d_in, n_out, channel, solver_options=None, workers=None, progress=None):
    """E(|i><j|) for all i <= j < d_in through the package's shear-frame channel.

    Returns ``(pairs, E)``: ``pairs`` an (n_pairs, 2) int array and ``E`` an
    (n_pairs, n_out, n_out) complex array; E(|j><i|) = E(|i><j|)^dag is implied.
    ``channel`` may hold kappa_ba, eta_in, eta_ch, eta_out, pn_in, t_final.
    """
    _check_channel(channel)
    opts = SOLVER_DEFAULT if solver_options is None else solver_options
    pairs = np.array([(i, j) for i in range(d_in) for j in range(i, d_in)], dtype=int)
    E = np.empty((len(pairs), n_out, n_out), dtype=complex)
    index = {(int(i), int(j)): k for k, (i, j) in enumerate(pairs)}
    tasks = [(int(i), int(j), d_in, n_out, channel, opts) for i, j in pairs]
    workers = workers or max(1, os.cpu_count() or 1)
    t0 = time.perf_counter(); done = 0
    if workers == 1:
        _init_worker()
        results = map(_solve_pair, tasks)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
        results = pool.map(_solve_pair, tasks, chunksize=8)
    for i, j, out in results:
        E[index[(i, j)]] = out
        done += 1
        if progress and (done % progress == 0 or done == len(tasks)):
            print(f"  {done}/{len(tasks)} pairs  {time.perf_counter() - t0:7.1f} s", flush=True)
    if workers != 1:
        pool.shutdown()
    return pairs, E


def apply_pairs(pairs, E, psi):
    """rho_out = sum_ij psi_i psi_j^* E(|i><j|) directly from the stored pairs (for checks)."""
    n_out = E.shape[1]
    rho = np.zeros((n_out, n_out), dtype=complex)
    for (i, j), Eij in zip(pairs, E):
        c = psi[i] * np.conj(psi[j])
        rho += c * Eij
        if i != j:
            rho += np.conj(c) * Eij.conj().T
    return rho


def trace_deficits(pairs, E):
    """1 - Tr E(|i><i|) for each i: how much of each basis state the output cutoff loses."""
    d = np.zeros(int(pairs[:, 0].max()) + 1)
    for (i, j), Eij in zip(pairs, E):
        if i == j:
            d[i] = 1.0 - np.trace(Eij).real
    return d


# ----------------------------------------------------------------------------- compression

def _choi_apply(pairs, E, V, d_in):
    """Apply the Choi matrix C = sum_ij E_ij (x) |i><j| to a block V of shape (d_in*n_out, m)."""
    n_out = E.shape[1]
    Vb = V.reshape(d_in, n_out, -1)
    out = np.zeros_like(Vb)
    for (i, j), Eij in zip(pairs, E):
        out[i] += Eij @ Vb[j]
        if i != j:
            out[j] += Eij.conj().T @ Vb[i]
    return out.reshape(V.shape)


def kraus_from_pairs(pairs, E, d_in, k_max=3000, n_iter=3, tail=1e-6, seed=0, k_start=128):
    """Kraus operators from the stored pairs by a randomised eigendecomposition of the Choi matrix.

    Returns ``(K, lam, info)``: ``K`` of shape (r, n_out, d_in), ``lam`` the kept Choi eigenvalues,
    ``info`` with the dropped trace and whether the rank exceeded ``k_max``.  The Choi trace is
    d_in (minus the output-cutoff deficits); eigenvalues are kept, largest first, until the
    dropped remainder is below ``tail`` (a trace-norm bound on the channel error; tail 1e-6
    changes QFIs by ~1e-7).  The subspace size starts at ``k_start`` and doubles until the
    remainder outside it is below ``tail`` or ``k_max`` is reached, so a low-rank channel (pure
    loss: rank ~20) costs seconds and a high-rank one (back-action with loss at 10 Hz is a
    partial x measurement: rank in the thousands) is still found.
    """
    n_out = E.shape[1]
    dim = d_in * n_out
    total = float(sum(np.trace(Eij).real for (i, j), Eij in zip(pairs, E) if i == j))
    rng = np.random.default_rng(seed)
    m = min(k_start, dim, k_max)
    while True:
        Q = rng.standard_normal((dim, m)) + 1j * rng.standard_normal((dim, m))
        Q, _ = np.linalg.qr(Q)
        for _ in range(n_iter):
            Q, _ = np.linalg.qr(_choi_apply(pairs, E, Q, d_in))
        CQ = _choi_apply(pairs, E, Q, d_in)
        B = Q.conj().T @ CQ
        B = 0.5 * (B + B.conj().T)
        lam, S = np.linalg.eigh(B)
        order = np.argsort(lam)[::-1]
        lam, S = np.clip(lam[order], 0.0, None), S[:, order]
        uncomputed = total - float(lam.sum())
        if uncomputed <= tail or m >= min(k_max, dim):
            break
        m = min(2 * m, k_max, dim)
    rank_exceeded = uncomputed > tail and m < dim
    # keep the largest eigenvalues until the dropped remainder (computed tail + uncomputed) < tail
    dropped_if_cut_here = uncomputed + np.concatenate([np.cumsum(lam[::-1])[::-1][1:], [0.0]])
    r = int(np.searchsorted(-dropped_if_cut_here, -tail, side="left")) + 1 if not rank_exceeded else m
    r = max(1, min(r, m))
    lam, U = lam[:r], Q @ S[:, :r]
    # vec index = i * n_out + a  ->  K_k[a, i]
    K = (np.sqrt(lam)[:, None, None] * U.T.reshape(r, d_in, n_out)).transpose(0, 2, 1)
    info = dict(total=total, dropped=float(total - lam.sum()), uncomputed=uncomputed, rank_exceeded=rank_exceeded,
                k_max=k_max, subspace=m)
    return np.ascontiguousarray(K), lam, info


# ----------------------------------------------------------------------------- evaluation

def _gauss_hermite_phases(sigma, d_in, tol=1e-10, m_max=400):
    """Nodes/weights phi_q, w_q with sum_q w_q e^{i phi_q k} = e^{-sigma^2 k^2 / 2} for k < d_in to tol."""
    if sigma <= 0.0:
        return np.zeros(1), np.ones(1)
    k = np.arange(d_in)
    target = np.exp(-0.5 * sigma ** 2 * k ** 2)
    m = 8
    while True:
        t, w = np.polynomial.hermite_e.hermegauss(m)      # weight exp(-t^2/2)
        phi, w = sigma * t, w / w.sum()
        err = np.abs((w[:, None] * np.exp(1j * np.outer(phi, k))).sum(0) - target).max()
        if err < tol or m >= m_max:
            return phi, w
        m = int(m * 1.5)


def qfi_generator(W, x, x2=None):
    """QFI for d rho / d theta = -i [x, rho] when rho = W W^dag (W: n_out x r, any r).

    Uses the support of rho only: F = sum_{ij in supp} 2 (l_i - l_j)^2 / (l_i + l_j) |x_ij|^2
    + 4 sum_{i in supp} l_i (<u_i|x^2|u_i> - sum_{j in supp} |x_ij|^2)   (pairs with the kernel).
    """
    n_out, r = W.shape
    if x2 is None:
        x2 = x @ x
    if r < n_out:
        M = W.conj().T @ W
        lam, S = np.linalg.eigh(M)
        keep = lam > 1e-14 * max(lam.max(), 1e-300)
        lam, S = lam[keep], S[:, keep]
        U = (W @ S) / np.sqrt(lam)
    else:
        rho = W @ W.conj().T
        lam, U = np.linalg.eigh(rho)
        keep = lam > 1e-14 * max(lam.max(), 1e-300)
        lam, U = lam[keep], U[:, keep]
    XU = x @ U
    X = U.conj().T @ XU                       # x in the support basis
    diag_x2 = np.einsum("ai,ai->i", U.conj(), x2 @ U).real
    li, lj = lam[:, None], lam[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(li + lj > 0, (li - lj) ** 2 / (li + lj), 0.0)
    F_supp = 2.0 * np.sum(w * np.abs(X) ** 2)
    leak = diag_x2 - np.sum(np.abs(X) ** 2, axis=1)
    F_kernel = 4.0 * np.sum(lam * np.clip(leak, 0.0, None))
    return float(F_supp + F_kernel)


@dataclass
class KrausChannel:
    """A precomputed channel: K (r, n_out, d_in), derivative factor g, and its parameters."""
    K: np.ndarray
    g: float
    channel: dict
    lam: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.r, self.n_out, self.d_in = self.K.shape
        self.x = x_operator(self.n_out)
        self.x2 = self.x @ self.x
        self.n_in = np.arange(self.d_in)
        self._Kflat = self.K.reshape(self.r * self.n_out, self.d_in)
        self._phase_cache = {}

    # -- construction / io
    @classmethod
    def from_pairs(cls, pairs, E, d_in, channel, **kw):
        K, lam, info = kraus_from_pairs(pairs, E, d_in, **kw)
        if info["rank_exceeded"]:
            raise RuntimeError(f"Kraus rank exceeds k_max={info['k_max']}: {info['uncomputed']:.1e} of the Choi trace "
                               f"is outside the computed subspace (tail target {kw.get('tail', 1e-6):.0e}); raise k_max")
        return cls(K=K, g=derivative_factor(channel.get("eta_ch", 1.0), channel.get("eta_out", 1.0)),
                   channel=dict(channel), lam=lam, meta=dict(kraus=info))

    def save(self, path):
        np.savez_compressed(path, K=self.K, lam=self.lam if self.lam is not None else np.zeros(0),
                            g=self.g, channel=json.dumps(self.channel), meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls(K=z["K"], g=float(z["g"]), channel=json.loads(str(z["channel"])),
                   lam=z["lam"] if z["lam"].size else None, meta=json.loads(str(z["meta"])))

    # -- evaluation
    def _phases(self, pn_in):
        if pn_in not in self._phase_cache:
            self._phase_cache[pn_in] = _gauss_hermite_phases(pn_in, self.d_in)
        return self._phase_cache[pn_in]

    def output_factor(self, psi, pn_in=0.0):
        """W with rho_out = W W^dag for the pure input psi (optionally dephased by pn_in rad rms)."""
        psi = np.asarray(psi, dtype=complex)
        if psi.shape[0] != self.d_in:
            raise ValueError(f"psi has {psi.shape[0]} levels, channel input space is {self.d_in}")
        if pn_in <= 0.0:
            return (self._Kflat @ psi).reshape(self.r, self.n_out).T
        phi, w = self._phases(pn_in)
        Psi = np.exp(1j * np.outer(phi, self.n_in)) * psi[None, :] * np.sqrt(w)[:, None]   # (q, d_in)
        return (self._Kflat @ Psi.T).reshape(self.r, self.n_out, len(w)).transpose(1, 0, 2).reshape(self.n_out, -1)

    def output(self, psi, pn_in=0.0):
        W = self.output_factor(psi, pn_in)
        return W @ W.conj().T

    def qfi(self, psi, pn_in=0.0):
        """QFI for epsilon_a of the channel output of the pure input psi."""
        return self.g ** 2 * qfi_generator(self.output_factor(psi, pn_in), self.x, self.x2)

    # -- batched evaluation (a population of states at once; NumPy, or CuPy for a GPU)
    def use_device(self, xp=None):
        """Select the array module for batched evaluation: ``None``/NumPy, or ``cupy`` for a GPU.
        The Kraus operators and x are copied to the device once."""
        if xp is None:
            import numpy as xp
        self._xp = xp
        self._Kflat_dev = xp.asarray(self._Kflat)
        self._x_dev = xp.asarray(self.x)
        self._x2_dev = xp.asarray(self.x2)
        return self

    def qfi_batch(self, Psi, pn_in=0.0, chunk=None):
        """QFIs of a batch of pure inputs ``Psi`` (S, d_in) in one go; returns a NumPy array (S,).

        Same quantities as ``qfi`` (same Kraus operators, same phase-noise quadrature), evaluated
        as batched BLAS products and one batched eigendecomposition, in the output's support
        (rank r * n_phases) when that is smaller than n_out and in the full space otherwise.
        Runs on a GPU after ``use_device(cupy)``.  ``chunk`` bounds the memory: the work array is
        r * n_out * chunk * n_phases complex numbers.
        """
        if not hasattr(self, "_xp"):
            self.use_device(None)
        xp = self._xp
        Psi = np.asarray(Psi, dtype=complex)
        if Psi.ndim == 1:
            Psi = Psi[None, :]
        S = Psi.shape[0]
        phi, w = self._phases(pn_in) if pn_in > 0.0 else (np.zeros(1), np.ones(1))
        M = len(w)
        rM = self.r * M
        if chunk is None:
            chunk = max(1, int(1.5e8 // (self.r * self.n_out * M)))      # ~2.4 GB of complex128 at most
        out = np.empty(S)
        phase = (np.exp(1j * np.outer(phi, np.arange(self.d_in))) * np.sqrt(w)[:, None])   # (M, d_in)
        for s0 in range(0, S, chunk):
            P = Psi[s0:s0 + chunk]
            s = P.shape[0]
            Pq = (phase[None, :, :] * P[:, None, :]).reshape(s * M, self.d_in)            # (s*M, d_in)
            V = (self._Kflat_dev @ xp.asarray(Pq).T).reshape(self.r, self.n_out, s, M)
            W = xp.transpose(V, (2, 1, 0, 3)).reshape(s, self.n_out, rM)                  # rho_s = W_s W_s^H
            Wh = xp.conj(xp.transpose(W, (0, 2, 1)))
            if rM < self.n_out:
                G = Wh @ W                                                               # (s, rM, rM)
                lam, Sv = xp.linalg.eigh(0.5 * (G + xp.conj(xp.transpose(G, (0, 2, 1)))))
                mask = lam > 1e-14 * xp.maximum(lam.max(axis=1, keepdims=True), 1e-300)
                lam = xp.where(mask, lam, 0.0)
                U = (W @ Sv) / xp.sqrt(xp.where(mask, lam, 1.0))[:, None, :] * mask[:, None, :]
                Uh = xp.conj(xp.transpose(U, (0, 2, 1)))
                X = Uh @ (self._x_dev @ U)                                                # (s, rM, rM)
                diag_x2 = xp.real(xp.sum(xp.conj(U) * (self._x2_dev @ U), axis=1))      # (s, rM)
                leak = xp.clip(diag_x2 - xp.sum(xp.abs(X) ** 2, axis=2), 0.0, None)
                kernel = 4.0 * xp.sum(lam * leak, axis=1)
            else:
                rho = W @ Wh
                lam, U = xp.linalg.eigh(0.5 * (rho + xp.conj(xp.transpose(rho, (0, 2, 1)))))
                lam = xp.clip(lam, 0.0, None)
                X = xp.conj(xp.transpose(U, (0, 2, 1))) @ (self._x_dev @ U)
                kernel = 0.0
            li = lam[:, :, None]; lj = lam[:, None, :]
            den = li + lj
            wgt = xp.where(den > 1e-300, (li - lj) ** 2 / xp.where(den > 1e-300, den, 1.0), 0.0)
            F = 2.0 * xp.sum(wgt * xp.abs(X) ** 2, axis=(1, 2)) + kernel
            out[s0:s0 + s] = np.asarray(F.get() if hasattr(F, "get") else F)
        return self.g ** 2 * out


def dephase(rho, pn_in):
    """The package's input dephasing stage in closed form: rho_ij -> rho_ij exp(-sigma^2 (i-j)^2 / 2)."""
    n = np.arange(rho.shape[0])
    return rho * np.exp(-0.5 * pn_in ** 2 * (n[:, None] - n[None, :]) ** 2)
