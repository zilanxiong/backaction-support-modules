"""QFI optimisation over the paper's state families on precomputed Kraus channels.

Cost (paper, eq. 78):  f(x) = - sum_c w_c F_c[psi(x)] + w_n max(0, <n> - N_target)^2
with box bounds handled by the optimisers.  Two phases as in the paper: a global
evolutionary search (SciPy differential evolution here; the paper used ECA) followed by
L-BFGS-B refinement.  Several channels (frequencies) can be summed with weights, which is
the 'one robust state for the band' problem; one channel is the per-frequency optimum.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .ansatz import FAMILIES, bounds, build_state, mean_photon, pad_params


@dataclass
class Objective:
    channels: list                      # KrausChannel objects
    family: str
    nsup: int
    n_target: float
    weights: np.ndarray | None = None
    pn_in: float = 0.0
    w_n: float = 1e6
    evaluations: int = field(default=0, init=False)

    def __post_init__(self):
        self.d = self.channels[0].d_in
        self.w = np.ones(len(self.channels)) if self.weights is None else np.asarray(self.weights, float)
        self.w = self.w / self.w.sum()

    def state(self, params):
        return build_state(self.family, params, self.nsup, self.d)

    def qfis(self, params):
        psi = self.state(params)
        return np.array([ch.qfi(psi, self.pn_in) for ch in self.channels])

    def __call__(self, params):
        self.evaluations += 1
        try:
            psi = self.state(params)
        except ValueError:
            return 1e10
        F = sum(w * ch.qfi(psi, self.pn_in) for w, ch in zip(self.w, self.channels))
        if not np.isfinite(F):
            return 1e10
        excess = mean_photon(psi) - self.n_target
        return -F + self.w_n * max(0.0, excess) ** 2

    def batch(self, params_T):
        """Costs of a whole population; ``params_T`` is (dim, S) as SciPy's vectorized DE passes it."""
        P = np.asarray(params_T, float)
        P = P.T if P.ndim == 2 else P[None, :]
        S = P.shape[0]
        self.evaluations += S
        Psi = np.zeros((S, self.d), dtype=complex); ok = np.ones(S, bool)
        for i, row in enumerate(P):
            try:
                Psi[i] = self.state(row)
            except ValueError:
                ok[i] = False
        F = np.zeros(S)
        for w, ch in zip(self.w, self.channels):
            F += w * ch.qfi_batch(Psi, self.pn_in)
        n = np.abs(Psi) ** 2 @ np.arange(self.d)
        cost = -F + self.w_n * np.clip(n - self.n_target, 0.0, None) ** 2
        cost[~ok | ~np.isfinite(cost)] = 1e10
        return cost


@dataclass
class Result:
    family: str
    nsup: int
    params: np.ndarray
    cost: float
    qfi: np.ndarray            # per channel
    weighted_qfi: float
    mean_photon: float
    evaluations: int
    seconds: float
    history: list = field(default_factory=list)


def optimize(channels, family, nsup, n_target, *, weights=None, pn_in=0.0, restarts=4, seed=0,
             x0=None, population=20, generations=500, max_evaluations=200_000, local_iter=200, tol=1e-8,
             verbose=False, device=None):
    """Global + local optimisation; returns the best ``Result`` over ``restarts`` seeds.

    Budget as in the paper: a population of ``population * nsup`` members for ``generations * nsup``
    generations (20 nsup and 500 nsup there), capped at ``max_evaluations`` cost evaluations per
    restart, then L-BFGS-B from the best member.  ``x0`` seeds the first population member.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {sorted(FAMILIES)}")
    obj = Objective(channels, family, nsup, n_target, weights, pn_in)
    for ch in channels:
        ch.use_device(device)                    # None: NumPy; cupy: the GPU
    bnds = bounds(family, nsup, obj.d, n_target)
    dim = len(bnds)
    members = max(population * nsup, 5)
    gens = generations * nsup
    if members * gens > max_evaluations:
        gens = max(10, max_evaluations // members)
    best, history = None, []
    t0 = time.perf_counter()
    for k in range(restarts):
        rng_seed = seed + k
        rng = np.random.default_rng(rng_seed)
        lo = np.array([b[0] for b in bnds]); hi = np.array([b[1] for b in bnds])
        pop = lo + (hi - lo) * rng.random((members, dim))               # SciPy wants the population explicitly
        if x0 is not None:
            pop[0] = np.clip(np.asarray(x0, float), lo, hi)
        n_before = obj.evaluations
        de = differential_evolution(obj.batch, bnds, init=pop, maxiter=gens, tol=tol, seed=rng_seed,
                                    polish=False, updating="deferred", vectorized=True)
        loc = minimize(obj, de.x, method="L-BFGS-B", bounds=bnds,
                       options=dict(maxiter=local_iter, ftol=1e-12, gtol=1e-9))
        x = loc.x if loc.fun <= de.fun else de.x
        cost = min(loc.fun, de.fun)
        history.append((rng_seed, float(de.fun), float(cost), obj.evaluations - n_before))
        if verbose:
            print(f"  restart {k}: global {-de.fun:.4f} -> local {-cost:.4f}  "
                  f"({obj.evaluations - n_before} evaluations, {time.perf_counter() - t0:.0f} s)", flush=True)
        if best is None or cost < best[0]:
            best = (cost, x)
    cost, x = best
    psi = obj.state(x)
    F = obj.qfis(x)
    return Result(family=family, nsup=nsup, params=np.asarray(x), cost=float(cost), qfi=F,
                  weighted_qfi=float(np.dot(obj.w, F)), mean_photon=mean_photon(psi),
                  evaluations=obj.evaluations, seconds=time.perf_counter() - t0, history=history)


def grow_components(channels, family, n_target, nsup_max, **kw):
    """Run nsup = 1..nsup_max, warm-starting each from the previous solution zero-padded."""
    out, x0 = [], None
    for nsup in range(1, nsup_max + 1):
        res = optimize(channels, family, nsup, n_target, x0=x0, **kw)
        out.append(res)
        x0 = pad_params(res.params, family, nsup, nsup + 1)
    return out
