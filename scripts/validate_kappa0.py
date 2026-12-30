"""Validation at kappa_ba = 0 against the group's previous paper.

Two checks on one precomputed channel (kappa_ba = 0, channel loss eta, phase noise applied
analytically at the input, N_target = 5):

  A. The paper's stored optimised states, reconstructed and quarter-turned to our signal
     orientation, pushed through the Kraus channel: their QFI must come back (up to the
     paper's own Fock truncation, N_basis 40-100 there, 100 here).
  B. Our optimiser (same families, bounds and search budget) must reach the paper's QFI at
     each number of components.

    python scripts/validate_kappa0.py --channel channels/loss_ch_eta0p95_k0.npz --pn 0 0.2 --nsup-max 3 --out results/validation_kappa0.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backaction_qfi.kraus import KrausChannel  # noqa: E402
from backaction_qfi.optimize import grow_components  # noqa: E402

PAPER_FAMILY = {"sqz_vac": "sqz_vac", "fock_sup": "fock", "sqz_coh": "disp_sqz"}


def paper_entries(state_type, eta, pn, n_target=5.0):
    from backaction_qfi.optimised import list_entries
    return [e for e in list_entries(state_type, "loss_ch", eta, pn) if np.isclose(e["N_target"], n_target)]


def check_stored_states(kc, eta, pn_values, nsup_max):
    import quantum_sensing as qs
    from backaction_qfi.optimised import quarter_turn
    rows = []
    for pn in pn_values:
        for st in PAPER_FAMILY:
            for e in sorted(paper_entries(st, eta, pn), key=lambda e: e["n_sups"]):
                if e["n_sups"] > nsup_max:
                    continue
                psi = quarter_turn(qs.reconstruct_state(e, N_basis=kc.d_in).unit()).full().ravel()
                ours = kc.qfi(psi, pn_in=pn)
                n = float(np.sum(np.arange(kc.d_in) * np.abs(psi) ** 2))
                rows.append(dict(pn=pn, state_type=st, nsup=e["n_sups"], paper_qfi=e["qfi"], paper_N_basis=e["N_basis"],
                                 paper_N_actual=e["N_actual"], mean_photon_here=n, ours_on_paper_state=ours,
                                 rel=ours / e["qfi"] - 1))
    return rows


def _optimise_one(args):
    path, family, pn, n_target, nsup_max, restarts, seed, device = args
    kc = KrausChannel.load(path)
    t0 = time.perf_counter()
    dev = __import__("cupy") if device == "cupy" else None
    res = grow_components([kc], family, n_target, nsup_max, pn_in=pn, restarts=restarts, seed=seed, device=dev)
    return [dict(pn=pn, family=family, nsup=r.nsup, qfi=float(r.weighted_qfi), mean_photon=r.mean_photon,
                 params=r.params.tolist(), evaluations=r.evaluations, seconds=round(time.perf_counter() - t0, 1))
            for r in res]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channel", required=True, help="Kraus channel at kappa_ba = 0 with channel loss")
    ap.add_argument("--pn", type=float, nargs="+", default=[0.0, 0.2])
    ap.add_argument("--nsup-max", type=int, default=3)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--families", nargs="+", default=list(PAPER_FAMILY), choices=list(PAPER_FAMILY))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-optimize", action="store_true", help="only check the stored states")
    ap.add_argument("--device", choices=["numpy", "cupy"], default="numpy",
                    help="cupy: score populations on the GPU (batched products); numpy: CPU")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    kc = KrausChannel.load(args.channel)
    if kc.channel.get("kappa_ba", 0.0) != 0.0 or "eta_ch" not in kc.channel:
        sys.exit(f"channel must be kappa_ba = 0 with channel loss; got {kc.channel}")
    eta = kc.channel["eta_ch"]
    print(f"channel {kc.channel}, d_in {kc.d_in}, n_out {kc.n_out}, Kraus rank {kc.r}", flush=True)

    print("\nA. paper's stored states on our channel", flush=True)
    stored = check_stored_states(kc, eta, args.pn, args.nsup_max)
    print(f"{'pn':>4} {'family':9} {'nsup':>4} {'paper QFI':>10} {'N_basis':>7} {'paper <n>':>9} {'<n> here':>9} {'ours':>10} {'rel':>9}")
    for r in stored:
        print(f"{r['pn']:4.2f} {r['state_type']:9} {r['nsup']:4d} {r['paper_qfi']:10.4f} {r['paper_N_basis']:7d} "
              f"{r['paper_N_actual']:9.4f} {r['mean_photon_here']:9.4f} {r['ours_on_paper_state']:10.4f} {r['rel']:+9.1e}", flush=True)
    print("(a state whose <n> here exceeds N_target carries photons the paper's smaller basis did not count;"
          " its QFI is then not attainable under the constraint)", flush=True)

    opt = []
    if not args.no_optimize:
        print("\nB. our optimiser vs the paper's best at each nsup", flush=True)
        jobs = [(args.channel, PAPER_FAMILY[st], pn, 5.0, args.nsup_max, args.restarts, 11 * k, args.device)
                for k, (pn, st) in enumerate((pn, st) for pn in args.pn for st in args.families)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for rows in ex.map(_optimise_one, jobs):
                opt.extend(rows)
                fam = rows[0]["family"]; pn = rows[0]["pn"]
                st = [k for k, v in PAPER_FAMILY.items() if v == fam][0]
                paper = {e["n_sups"]: e["qfi"] for e in paper_entries(st, eta, pn)}
                for r in rows:
                    p = paper.get(r["nsup"], float("nan"))
                    print(f"pn {pn:4.2f} {st:9} nsup {r['nsup']}: ours {r['qfi']:9.4f}  paper {p:9.4f}  "
                          f"(ours/paper - 1 = {r['qfi'] / p - 1:+.2e})  <n> {r['mean_photon']:.4f}  "
                          f"{r['evaluations']} evals, {r['seconds']} s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(channel=kc.channel, stored=stored, optimised=opt), indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
