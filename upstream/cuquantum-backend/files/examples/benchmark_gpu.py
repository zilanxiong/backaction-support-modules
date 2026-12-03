"""Benchmark: time of one QFI through the radiation-pressure channel, CPU vs GPU, vs cutoff.

One QFI = three channel solves (calculate_qfi's central difference) + one eigendecomposition,
for the squeezed vacuum at <n> = 5 with channel loss 0.95. Two back-action strengths:
kappa_ba = 0.95 (31.6 Hz, mild) and 9.53 (10 Hz, stiff: the step count grows with kappa*N).

    python examples/benchmark_gpu.py --device cpu --cutoffs 200 400 800
    python examples/benchmark_gpu.py --device gpu --cutoffs 200 400 800 1600 3200

Prints one line per (kappa, cutoff) with the QFI and the wall time, so the two runs can be
tabulated side by side. The QFI values must agree between devices to ~1e-8; the values at a
given cutoff are NOT converged in the cutoff at kappa = 9.53 (that needs thousands of levels
in the lab frame) - this script measures cost, not the physics.
"""
import argparse
import time

import numpy as np
import qutip as qt

import quantum_sensing as qs

SOLVER = dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--cutoffs", type=int, nargs="+", default=[200, 400, 800])
    ap.add_argument("--kappas", type=float, nargs="+", default=[0.95, 9.53])
    ap.add_argument("--eta-ch", type=float, default=0.95)
    args = ap.parse_args()

    # build the probe before switching the backend on (the GPU data layer holds no kets)
    r = np.arcsinh(np.sqrt(5.0))
    psi = (qt.squeeze(min(args.cutoffs), -r) * qt.fock(min(args.cutoffs), 0)).unit()
    if args.device == "gpu":
        qs.use_cuquantum()
        import cupy
        print("GPU:", cupy.cuda.runtime.getDeviceProperties(0)["name"].decode())
    print(f"device {args.device}  qutip {qt.__version__}  eta_ch {args.eta_ch}  squeezed vacuum, <n> = 5")
    print(f"{'kappa_ba':>9s} {'N':>6s} {'QFI':>12s} {'seconds':>9s}")
    for kappa in args.kappas:
        for N in args.cutoffs:
            t0 = time.perf_counter()
            F = qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_a",
                                 rho=psi, N_basis=N, kappa_ba=kappa, eta_ch=args.eta_ch, solver_options=SOLVER)
            print(f"{kappa:9.3f} {N:6d} {F:12.6f} {time.perf_counter() - t0:9.1f}", flush=True)


if __name__ == "__main__":
    main()
