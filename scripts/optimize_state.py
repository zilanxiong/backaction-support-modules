"""Optimise a state family on precomputed Kraus channels.

    # per-frequency optimum, squeezed-vacuum superpositions with 1..3 components
    python scripts/optimize_state.py --channels channels/stack/f0010.000.npz --family sqz_vac --nsup-max 3 --n-target 5
    # one state for the band (all 9 channels, weights uniform in log f), with 30 mrad input phase noise
    python scripts/optimize_state.py --channels channels/stack/*.npz --family disp_sqz --nsup-max 2 --n-target 5 --pn-in 0.03

Writes a JSON record per nsup (parameters, QFI per channel, <n>, bookkeeping) to --out.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# One evaluation is a few small matrix products (~3 ms); multithreaded BLAS makes it 100x slower
# through thread start-up and contention.  Parallelise across restarts/families with processes.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backaction_qfi.kraus import KrausChannel  # noqa: E402
from backaction_qfi.optimize import grow_components  # noqa: E402
from backaction_qfi.ansatz import FAMILIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channels", nargs="+", required=True, help="Kraus channel .npz files (one per frequency)")
    ap.add_argument("--family", choices=sorted(FAMILIES), required=True)
    ap.add_argument("--nsup-max", type=int, default=2)
    ap.add_argument("--n-target", type=float, default=5.0)
    ap.add_argument("--pn-in", type=float, default=0.0, help="input phase noise (rad rms), applied analytically")
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--population", type=int, default=20, help="population members per component (paper: 20 nsup)")
    ap.add_argument("--generations", type=int, default=500, help="generations per component (paper: 500 nsup)")
    ap.add_argument("--device", choices=["numpy", "cupy"], default="numpy",
                    help="cupy: score populations on the GPU (batched products); numpy: CPU")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    channels = [KrausChannel.load(p) for p in sorted(args.channels)]
    freqs = [c.meta.get("freq_hz") for c in channels]
    print(f"{len(channels)} channel(s): f = {freqs} Hz, kappa = {[round(c.channel['kappa_ba'], 4) for c in channels]}", flush=True)
    t0 = time.perf_counter()
    device = __import__("cupy") if args.device == "cupy" else None
    results = grow_components(channels, args.family, args.n_target, args.nsup_max, pn_in=args.pn_in,
                              restarts=args.restarts, seed=args.seed, population=args.population, generations=args.generations,
                              verbose=True, device=device)
    records = []
    for r in results:
        print(f"{args.family} nsup={r.nsup}: weighted QFI {r.weighted_qfi:.4f}  <n> {r.mean_photon:.4f}  "
              f"per channel {np.round(r.qfi, 4).tolist()}  ({r.evaluations} evaluations, {r.seconds:.0f} s)", flush=True)
        records.append(dict(family=r.family, nsup=r.nsup, params=r.params.tolist(), weighted_qfi=r.weighted_qfi,
                            qfi=r.qfi.tolist(), freq_hz=freqs, mean_photon=r.mean_photon, n_target=args.n_target,
                            pn_in=args.pn_in, channel=channels[0].channel, evaluations=r.evaluations,
                            seconds=r.seconds, restarts=r.history))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(records, indent=1))
    print(f"wrote {args.out}  (total {time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
