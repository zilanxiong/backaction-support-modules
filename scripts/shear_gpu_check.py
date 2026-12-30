"""Does the cuQuantum backend handle the shear frame (time-dependent collapse operators)?

Runs the same QFI three ways on one GPU node and prints them side by side:
  CPU, frame="shear"      (reference; also compared with a closed form)
  GPU, frame="shear"      (the question)
  GPU, frame="lab"        (known to work)
and times one shear-frame solve at 224 levels on each device, so the per-solve
speed can be compared at the size the shear frame actually uses.

Run:  sbatch --qos=debug --time=00:30:00 scripts/shear_gpu_check.slurm
"""
import time
import numpy as np
import qutip as qt
import quantum_sensing as qs

OPTS = dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)
N, eta, kappa = 224, 0.95, 9.53
closed = 4 * eta / (1 + eta * (1 - eta) * kappa ** 2)       # coherent probe, output loss, any kappa

def qfi(psi, **ch):
    t0 = time.perf_counter()
    F = qs.calculate_qfi(dynamics=qs.get_state_single_mode_rp, param_type="epsilon_a",
                         rho=psi, N_basis=N, kappa_ba=kappa, eta_out=eta, solver_options=OPTS, **ch)
    return F, time.perf_counter() - t0

coh = qt.coherent(N, np.sqrt(5.0))
sqz = (qt.squeeze(N, -np.arcsinh(np.sqrt(5.0))) * qt.fock(N, 0)).unit()   # build probes before the switch

print(f"closed form (coherent, eta_out={eta}, kappa={kappa}): {closed:.6f}", flush=True)
Fc, tc = qfi(coh, frame="shear"); Fs, ts = qfi(sqz, frame="shear")
print(f"CPU shear : coherent {Fc:.6f} ({tc:5.1f} s)   squeezed {Fs:.6f} ({ts:5.1f} s)", flush=True)

qs.use_cuquantum()
try:
    Fc_g, tc_g = qfi(coh, frame="shear"); Fs_g, ts_g = qfi(sqz, frame="shear")
    print(f"GPU shear : coherent {Fc_g:.6f} ({tc_g:5.1f} s)   squeezed {Fs_g:.6f} ({ts_g:5.1f} s)", flush=True)
    ok = abs(Fc_g / Fc - 1) < 1e-6 and abs(Fs_g / Fs - 1) < 1e-6
    print("GPU shear frame:", "AGREES with CPU to 1e-6" if ok else "DISAGREES with CPU", flush=True)
except Exception as e:                                   # noqa: BLE001
    print(f"GPU shear : FAILED: {type(e).__name__}: {e}", flush=True)
try:
    Fl, tl = qfi(coh, frame="lab")
    print(f"GPU lab   : coherent {Fl:.6f} ({tl:5.1f} s)  [lab frame at 224 levels is not converged at kappa 9.5; timing only]", flush=True)
except Exception as e:                                   # noqa: BLE001
    print(f"GPU lab   : FAILED: {type(e).__name__}: {e}", flush=True)
