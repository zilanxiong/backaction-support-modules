"""QFI vs frequency under radiation-pressure back-action, on the GPU when available.

Sweeps a few fixed probes (coherent, squeezed vacuum, Fock) at <n> = 5 through
``get_state_single_mode_rp`` over 10 Hz - 1 kHz for current-LIGO kappa_ba(Omega), climbing a
Fock-cutoff ladder at each point until the QFI stops changing. Lossless by default; pass
loss / phase-noise settings on the command line to see the frequency dependence appear.

    python examples/radiation_pressure_qfi_gpu.py                     # back-action only
    python examples/radiation_pressure_qfi_gpu.py --eta-ch 0.95       # + channel loss
    python examples/radiation_pressure_qfi_gpu.py --quick             # 3 high frequencies: a smoke test (CPU-friendly)
    python examples/radiation_pressure_qfi_gpu.py --frame shear --eta-ch 0.95   # full band in minutes on a CPU

With ``qutip-cuquantum`` installed and a CUDA GPU present the channel runs on the GPU
(``use_cuquantum``); otherwise it runs on the CPU with identical results. Without loss the
QFI must equal 8 Var(x) of the input at every frequency (the shear x^2 commutes with the
signal generator x); the script prints that check.
"""
import argparse
import time

import numpy as np
import qutip as qt

import quantum_sensing as qs

SOLVER = dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)     # tight enough for calculate_qfi's central difference
NBAR, N_PROBE, GROWTH = 5, 160, 1.4      # N_PROBE = the ladder floor: the state is padded up, never cut


def probes(nbar, N):
    """Fixed probes at mean photon number nbar, built at N levels (160 is ample for nbar = 5)."""
    r = np.arcsinh(np.sqrt(nbar))
    return {
        "coherent": qt.coherent(N, np.sqrt(nbar)),
        "squeezed vacuum (p-squeezed)": (qt.squeeze(N, -r) * qt.fock(N, 0)).unit(),   # x anti-squeezed: best for epsilon_a
        "Fock": qt.fock(N, int(nbar)),
    }


def var_x(psi):
    a = qt.destroy(psi.shape[0]); x = (a + a.dag()) / np.sqrt(2)
    return float(np.real(qt.expect(x * x, psi) - qt.expect(x, psi) ** 2))


def cutoff_ladder(kappa, n_rungs=6, frame="lab"):
    """Cutoffs to try. Lab frame: the sheared state's extent grows with kappa (~150 kappa levels
    to start). Shear frame: the state does not stretch, so the ladder is the same at every kappa."""
    N0 = int(max(160, 150 * kappa)) if frame == "lab" else 160
    return [int(N0 * GROWTH ** i) for i in range(n_rungs)]


def converged_qfi(psi, kappa, channel, rtol=1e-3):
    """Climb the ladder until two consecutive cutoffs agree to rtol. The probe is built once;
    get_state_single_mode zero-pads it to each N_basis."""
    history = []
    for N in cutoff_ladder(kappa, frame=channel.get("frame", "lab")):
        F = qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_a",
                             rho=psi, N_basis=N, kappa_ba=kappa, solver_options=SOLVER, **channel)
        history.append((N, F))
        if len(history) >= 2 and abs(history[-1][1] - history[-2][1]) <= rtol * abs(F):
            return F, N, True
    return F, N, False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eta-in", type=float, default=1.0)
    ap.add_argument("--pn-in", type=float, default=0.0)
    ap.add_argument("--eta-ch", type=float, default=1.0)
    ap.add_argument("--eta-out", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true", help="3 frequencies (1 kHz, 316 Hz, 100 Hz) instead of 25")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU even if available")
    ap.add_argument("--frame", choices=["lab", "shear"], default="lab",
                    help="lab: Fock basis as is (cutoff grows with kappa); shear: frame moving with the "
                         "shear, ~200 levels at any kappa (CPU is enough; forces --cpu)")
    args = ap.parse_args()
    channel = dict(eta_in=args.eta_in, pn_in=args.pn_in, eta_ch=args.eta_ch, eta_out=args.eta_out, frame=args.frame)
    if args.frame == "shear":
        args.cpu = True
    lossless = all(v == 1.0 for k, v in channel.items() if k.startswith("eta")) and args.pn_in == 0.0

    # 1. Build every input state BEFORE switching the GPU backend on: with the backend as the
    #    default data type QuTiP can no longer create kets.
    states = probes(NBAR, N_PROBE)
    refs = {name: 8 * var_x(psi) for name, psi in states.items()}        # lossless closed form

    # 2. GPU if possible.
    device = "cpu"
    if not args.cpu:
        try:
            qs.use_cuquantum()
            device = "gpu"
        except ImportError as err:
            print(f"(qutip-cuquantum not available, running on CPU: {err})")
    print(f"device: {device}   frame: {args.frame}   channel: {channel}   nbar = {NBAR}")

    # 3. Sweep, high frequencies first (they are cheap).
    freqs = np.array([1000.0, 316.2, 100.0]) if args.quick else np.logspace(1, 3, 25)[::-1]
    print(f"{'probe':30s} {'f (Hz)':>8s} {'kappa_ba':>9s} {'QFI':>10s} {'N':>5s}  conv  " + ("8 Var(x)" if lossless else ""))
    for name, psi in states.items():
        for f in freqs:
            kappa = float(qs.rp_kappa(2 * np.pi * f))
            t0 = time.perf_counter()
            F, N, ok = converged_qfi(psi, kappa, channel)
            tail = f"{refs[name]:10.4f}  (rel. dev. {F / refs[name] - 1:+.1e})" if lossless else ""
            print(f"{name:30s} {f:8.2f} {kappa:9.4f} {F:10.4f} {N:5d}  {'ok ' if ok else 'NO '}  {tail}  [{time.perf_counter() - t0:.0f} s]",
                  flush=True)


if __name__ == "__main__":
    main()
