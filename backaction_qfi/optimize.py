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
             x0=None, popsize=20, maxiter=500, local_iter=200, tol=1e-8, verbose=False):
    """Global + local optimisation; returns the best ``Result`` over ``restarts`` seeds."""
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {sorted(FAMILIES)}")
    obj = Objective(channels, family, nsup, n_target, weights, pn_in)
    bnds = bounds(family, nsup, obj.d, n_target)
    best, history = None, []
    t0 = time.perf_counter()
    for k in range(restarts):
        rng_seed = seed + k
        init = "latinhypercube"
        if x0 is not None:
            # seed the population with the warm start (paper: previous solution seeds the initial population)
            dim = len(bnds)
            rng = np.random.default_rng(rng_seed)
            pop = np.array([lo + (hi - lo) * rng.random() for lo, hi in bnds] * 1).reshape(1, dim)
            pop = np.vstack([np.asarray(x0, float)[None, :],
                             np.array([[lo + (hi - lo) * r for (lo, hi), r in zip(bnds, row)]
                                       for row in rng.random((max(popsize * nsup - 1, 4), dim))])])
            init = pop
        de = differential_evolution(obj, bnds, init=init, popsize=popsize * nsup, maxiter=maxiter * nsup,
                                    tol=tol, seed=rng_seed, polish=False, updating="deferred", workers=1)
        loc = minimize(obj, de.x, method="L-BFGS-B", bounds=bnds,
                       options=dict(maxiter=local_iter, ftol=1e-12, gtol=1e-9))
        x = loc.x if loc.fun <= de.fun else de.x
        cost = min(loc.fun, de.fun)
        history.append((rng_seed, float(de.fun), float(cost)))
        if verbose:
            print(f"  restart {k}: global {-de.fun:.4f} -> local {-cost:.4f}  ({obj.evaluations} evaluations)", flush=True)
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
