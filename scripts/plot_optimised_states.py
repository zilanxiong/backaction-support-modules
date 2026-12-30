"""Presentation figures from the kappa_ba = 0 validation record.

    python scripts/plot_optimised_states.py --validation results/validation_kappa0_cupy.json --out-dir figures

Writes
  kappa0_wigner.pdf      Wigner functions: our optimised state (top) above the paper's best stored
                         state (bottom), per family and phase-noise value, in the paper's orientation
                         (its signal is epsilon_p, ours epsilon_a: a quarter turn) at 200 Fock levels.
  kappa0_validation.pdf  QFI against number of superposition components, ours (filled) vs the paper
                         (open), one panel per phase-noise value.
Same typography as the sweep notebooks (DejaVu Serif, dashed grid).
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
from backaction_qfi.optimised import best_entry, list_entries, rotate  # noqa: E402
import quantum_sensing as qs  # noqa: E402

PAPER_FAMILY = {"fock": "fock_sup", "sqz_vac": "sqz_vac", "disp_sqz": "sqz_coh"}
LABEL = {"fock": "Fock sup.", "sqz_vac": "Sqz. vac. sup.", "disp_sqz": "Disp. sqz. sup."}
COLOR = {"fock": "#1f77b4", "sqz_vac": "#d62728", "disp_sqz": "#2ca02c"}
MARKER = {"fock": "o", "sqz_vac": "s", "disp_sqz": "^"}
N_PLOT = 200

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.grid": True, "grid.linestyle": "--",
    "grid.alpha": 0.5, "legend.frameon": True, "legend.framealpha": 0.95, "figure.dpi": 150,
})


def to_qobj(psi_vec, N=N_PLOT):
    v = np.zeros(N, dtype=complex); v[: len(psi_vec)] = psi_vec
    return qt.Qobj(v).unit()


def wigner_figure(rec, out, xmax=5.0, d_in=100):
    eta = rec["channel"]["eta_ch"]; opt = rec["optimised"]
    keys = sorted({(r["pn"], r["family"]) for r in opt}, key=lambda k: (k[0], list(PAPER_FAMILY).index(k[1])))
    xvec = np.linspace(-xmax, xmax, 161)
    fig, axes = plt.subplots(2, len(keys), figsize=(2.3 * len(keys) + 0.8, 5.2), squeeze=False,
                             gridspec_kw=dict(wspace=0.08, hspace=0.32))
    last = None
    for col, (pn, fam) in enumerate(keys):
        ours = max((r for r in opt if r["pn"] == pn and r["family"] == fam), key=lambda r: r["qfi"])
        q_ours = rotate(to_qobj(build_state(fam, ours["params"], ours["nsup"], d_in)), -0.5 * np.pi)
        e = best_entry(PAPER_FAMILY[fam], "loss_ch", eta, pn, 5.0)
        q_paper = qs.reconstruct_state(e, N_basis=N_PLOT).unit()
        panels = ((q_ours, f"{LABEL[fam]}, {ours['nsup']} comp.\n$F = {ours['qfi']:.2f}$"),
                  (q_paper, f"{LABEL[fam]}, {e['n_sups']} comp.\n$F = {e['qfi']:.2f}$"))
        for row, (q, title) in enumerate(panels):
            W = qt.wigner(q, xvec, xvec); lim = np.abs(W).max()
            ax = axes[row, col]
            last = ax.imshow(W / lim, extent=(-xmax, xmax, -xmax, xmax), origin="lower", cmap="RdBu_r",
                             vmin=-1, vmax=1, interpolation="bilinear")
            ax.grid(False); ax.set_title(title, fontsize=9)
            ax.set_xticks([-4, 0, 4]); ax.set_yticks([-4, 0, 4])
            if row == 1:
                ax.set_xlabel(rf"$x$  ($\sigma_\phi = {pn}$ rad)")
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(r"$p$")
            else:
                ax.set_yticklabels([])
    for row, text in enumerate(("This work", "Previous paper")):
        axes[row, 0].text(-0.42, 0.5, text, transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="center", fontsize=11, fontweight="bold")
    cb = fig.colorbar(last, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label(r"$W / |W|_{\max}$")
    fig.suptitle(rf"Optimised states, $\kappa_{{ba}} = 0$, channel loss $\eta_{{ch}} = {eta}$, $\langle n\rangle \leq 5$",
                 fontweight="bold", y=0.99)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")


def validation_figure(rec, out):
    eta = rec["channel"]["eta_ch"]; opt = rec["optimised"]
    pns = sorted({r["pn"] for r in opt})
    fig, axes = plt.subplots(1, len(pns), figsize=(3.6 * len(pns), 3.4), sharey=True, squeeze=False)
    for ax, pn in zip(axes[0], pns):
        for fam, st in PAPER_FAMILY.items():
            ours = sorted((r for r in opt if r["pn"] == pn and r["family"] == fam), key=lambda r: r["nsup"])
            if not ours:
                continue
            paper = {e["n_sups"]: e["qfi"] for e in list_entries(st, "loss_ch", eta, pn) if np.isclose(e["N_target"], 5)}
            ns = [r["nsup"] for r in ours]
            ax.plot(ns, [r["qfi"] for r in ours], "-", marker=MARKER[fam], color=COLOR[fam], ms=7, label=f"{LABEL[fam]} (this work)")
            pn_ns = [n for n in ns if n in paper]
            ax.plot(pn_ns, [paper[n] for n in pn_ns], linestyle="none", marker=MARKER[fam], mfc="none", mec=COLOR[fam],
                    mew=1.5, ms=11, label=f"{LABEL[fam]} (previous paper)")
        ax.set_title(rf"$\sigma_\phi = {pn}$ rad")
        ax.set_xlabel("Number of superposition components")
        ax.set_xticks(sorted({r["nsup"] for r in opt}))
    axes[0, 0].set_ylabel(r"$F$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    fig.suptitle(rf"Reproduction of the previous paper at $\kappa_{{ba}} = 0$, $\eta_{{ch}} = {eta}$, $\langle n\rangle \leq 5$",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--validation", required=True, help="JSON written by validate_kappa0.py")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--xmax", type=float, default=5.0)
    args = ap.parse_args()
    rec = json.loads(Path(args.validation).read_text())
    if not rec["optimised"]:
        sys.exit("no optimiser results in the record (was it run with --no-optimize?)")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    wigner_figure(rec, Path(args.out_dir) / "kappa0_wigner.pdf", args.xmax)
    validation_figure(rec, Path(args.out_dir) / "kappa0_validation.pdf")


if __name__ == "__main__":
    main()
