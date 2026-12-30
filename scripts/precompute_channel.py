"""Precompute the package's radiation-pressure channel as Kraus operators for one parameter point.

    python scripts/precompute_channel.py --freq-hz 10 --eta-ch 0.99 --eta-out 0.90 --out channels/stack/f010.0.npz

Pushes every |i><j| of a d_in-level input space through quantum_sensing.get_state_single_mode_rp
(frame="shear") in parallel on the CPU cores, compresses the result to Kraus operators, checks
it against the stored outputs and the package on a few probes, and saves it.  CPU only: at
~200 output levels the GPU is slower than a core, and this parallelises across cores.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backaction_qfi.kraus import (KrausChannel, precompute_channel, apply_pairs, trace_deficits,  # noqa: E402
                                  SOLVER_DEFAULT)
from backaction_qfi.ansatz import squeezed_vacuum  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--freq-hz", type=float, help="GW frequency; kappa_ba = quantum_sensing.rp_kappa(2 pi f)")
    g.add_argument("--kappa", type=float, help="kappa_ba directly")
    ap.add_argument("--eta-in", type=float, default=1.0)
    ap.add_argument("--eta-ch", type=float, default=1.0)
    ap.add_argument("--eta-out", type=float, default=1.0)
    ap.add_argument("--pn-in", type=float, default=0.0,
                    help="input phase noise (rad rms) baked into the channel; usually left 0 and applied "
                         "analytically at evaluation time instead (KrausChannel.qfi(psi, pn_in=...))")
    ap.add_argument("--d-in", type=int, default=100, help="input Fock levels (paper: 100 for squeezed families at nbar 5)")
    ap.add_argument("--n-out", type=int, default=224, help="output Fock levels (the sweeps converge at 224 at kappa 9.5)")
    ap.add_argument("--k-max", type=int, default=3000, help="largest Kraus rank the compression will look for "
                    "(back-action with loss has rank in the thousands at 10 Hz)")
    ap.add_argument("--tail", type=float, default=1e-6, help="Choi trace allowed to be dropped (QFI error ~ tail/10)")
    ap.add_argument("--workers", type=int, default=0, help="processes (default: all cores)")
    ap.add_argument("--rtol", type=float, default=SOLVER_DEFAULT["rtol"])
    ap.add_argument("--atol", type=float, default=SOLVER_DEFAULT["atol"])
    ap.add_argument("--out", required=True, help="output .npz")
    args = ap.parse_args()

    import quantum_sensing as qs
    kappa = float(qs.rp_kappa(2 * np.pi * args.freq_hz)) if args.freq_hz is not None else args.kappa
    channel = dict(kappa_ba=kappa)
    for k in ("eta_in", "eta_ch", "eta_out", "pn_in"):
        v = getattr(args, k)
        if (k.startswith("eta") and v < 1.0) or (k == "pn_in" and v > 0.0):
            channel[k] = v
    opts = dict(SOLVER_DEFAULT, rtol=args.rtol, atol=args.atol)
    workers = args.workers or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    print(f"channel {channel}  d_in {args.d_in}  n_out {args.n_out}  workers {workers}", flush=True)

    t0 = time.perf_counter()
    pairs, E = precompute_channel(args.d_in, args.n_out, channel, solver_options=opts, workers=workers, progress=500)
    t_solve = time.perf_counter() - t0
    deficit = trace_deficits(pairs, E)
    print(f"solves done in {t_solve:.0f} s; largest trace deficit {deficit.max():.2e} (basis state {deficit.argmax()})", flush=True)

    t1 = time.perf_counter()
    kc = KrausChannel.from_pairs(pairs, E, args.d_in, channel, k_max=args.k_max, tail=args.tail)
    t_kraus = time.perf_counter() - t1
    print(f"Kraus rank {kc.r} (k_max {args.k_max}) in {t_kraus:.0f} s; dropped Choi trace {kc.meta['kraus']['dropped']:.1e} of {kc.meta['kraus']['total']:.6f}", flush=True)

    # checks: compression vs stored pairs, and QFI vs the package for two probes
    import qutip as qt
    probes = {"coherent": np.array(qt.coherent(args.d_in, np.sqrt(5.0)).full()).ravel(),
              "squeezed": squeezed_vacuum(-np.arcsinh(np.sqrt(5.0)), args.d_in)}
    report = {}
    for name, psi in probes.items():
        comp = float(np.abs(kc.output(psi) - apply_pairs(pairs, E, psi)).max())
        F_k = kc.qfi(psi)
        F_p = qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_a", rho=qt.Qobj(psi),
                               N_basis=args.n_out, frame="shear",
                               solver_options=dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000), **channel)
        report[name] = dict(qfi_kraus=F_k, qfi_package=F_p, rel_dev=F_k / F_p - 1, compression_err=comp)
        print(f"  {name:9s} QFI kraus {F_k:.6f}  package {F_p:.6f}  rel {F_k / F_p - 1:+.1e}  compression {comp:.1e}", flush=True)
    kc.meta = dict(kraus=kc.meta["kraus"], freq_hz=args.freq_hz, d_in=args.d_in, n_out=args.n_out, solver=opts, seconds_solve=t_solve,
                   seconds_kraus=t_kraus, trace_deficit_max=float(deficit.max()), checks=report, workers=workers)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    kc.save(args.out)
    print(f"saved {args.out}  ({os.path.getsize(args.out) / 1e6:.0f} MB)", flush=True)
    worst = max(abs(r["rel_dev"]) for r in report.values())
    if worst > 1e-5 or deficit.max() > 1e-7:
        print("WARNING: checks outside tolerance; raise --n-out or --k-max", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
