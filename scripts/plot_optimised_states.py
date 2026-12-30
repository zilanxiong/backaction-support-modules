"""Wigner functions of our optimised states next to the paper's stored states.

    python scripts/plot_optimised_states.py --validation results/validation_kappa0_cupy.json --out figures/kappa0_wigner.pdf

For each (phase noise, family) in the validation record the best component count is shown:
top row ours, bottom row the paper's best stored state at the same (eta, pn, N_target).  Both are
drawn in the paper's orientation (its signal is epsilon_p; ours is epsilon_a, a quarter turn
away), at 200 Fock levels like the paper's figures.  The title of each panel carries the QFI.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import qutip as qt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backaction_qfi.ansatz import build_state  # noqa: E402
from backaction_qfi.optimised import best_entry, rotate  # noqa: E402
import quantum_sensing as qs  # noqa: E402

PAPER_FAMILY = {"fock": "fock_sup", "sqz_vac": "sqz_vac", "disp_sqz": "sqz_coh"}
N_PLOT = 200


def to_qobj(psi_vec, N=N_PLOT):
    v = np.zeros(N, dtype=complex); v[: len(psi_vec)] = psi_vec
    return qt.Qobj(v).unit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validation", required=True, help="JSON written by validate_kappa0.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--xmax", type=float, default=5.0)
    args = ap.parse_args()

    rec = json.loads(Path(args.validation).read_text())
    eta = rec["channel"]["eta_ch"]
    opt = rec["optimised"]
    if not opt:
        sys.exit("no optimiser results in the record (was it run with --no-optimize?)")
    keys = sorted({(r["pn"], r["family"]) for r in opt}, key=lambda k: (k[0], list(PAPER_FAMILY).index(k[1])))
    xvec = np.linspace(-args.xmax, args.xmax, 161)
    fig, axes = plt.subplots(2, len(keys), figsize=(2.6 * len(keys), 5.4), squeeze=False)
    d_in = 100
    for col, (pn, fam) in enumerate(keys):
        ours = max((r for r in opt if r["pn"] == pn and r["family"] == fam), key=lambda r: r["qfi"])
        psi_ours = build_state(fam, ours["params"], ours["nsup"], d_in)
        q_ours = rotate(to_qobj(psi_ours), -0.5 * np.pi)                 # our x-signal orientation -> the paper's p-signal one
        e = best_entry(PAPER_FAMILY[fam], "loss_ch", eta, pn, 5.0)
        q_paper = qs.reconstruct_state(e, N_basis=N_PLOT).unit()
        for row, (q, title) in enumerate(((q_ours, f"ours: {fam}, {ours['nsup']} comp.\nF = {ours['qfi']:.3f}"),
                                          (q_paper, f"paper: {PAPER_FAMILY[fam]}, {e['n_sups']} comp.\nF = {e['qfi']:.3f}"))):
            W = qt.wigner(q, xvec, xvec)
            lim = np.abs(W).max()
            ax = axes[row, col]
            ax.contourf(xvec, xvec, W, 60, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_title(title, fontsize=8)
            ax.set_aspect("equal")
            if row == 1:
                ax.set_xlabel(rf"$x$   ($\sigma_\phi$ = {pn})")
            if col == 0:
                ax.set_ylabel(r"$p$")
    fig.suptitle(rf"Optimised states at $\kappa_{{ba}} = 0$, channel loss $\eta = {eta}$, $\langle n\rangle \leq 5$", y=0.995)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
