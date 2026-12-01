# Proposed change to `shruti-jm/quantum-sensing` (Python package): GPU option

`cuquantum-backend.patch` is a git patch against the Python package as of the copy
vendored in `ligo-backaction-qfi` (`python/quantum_sensing/` in the group's repo).
`files/` holds the three changed/added package files and the test file in full, for
reading or for copying by hand if the patch does not apply.

## What it changes

* `dynamics.py`
  * `get_state_single_mode(..., solver_options=None)`: forwarded as `options` to its
    three `mesolve` calls (the Julia port's `solver_kwargs`). Default `None` keeps the
    current behaviour exactly. `get_state_single_mode_rp` passes it through via `**kwargs`.
  * `_ensure_dm(state, N_basis)`: zero-pads an input state built at a smaller cutoff to
    `N_basis` (error, not silent truncation, if it is larger). Lets one probe serve a whole
    Fock-cutoff convergence ladder, and is what makes the GPU backend convenient (see below).
* `gpu.py` (new): `use_cuquantum(enable=True, ctx=None)` switches the qutip-cuquantum
  backend on/off; module docstring with usage, the build-states-first rule, and the H200
  numbers. `qutip-cuquantum` is an optional dependency (`pip install "qutip-cuquantum[cuda12]"`).
* `__init__.py`: exports `use_cuquantum`.
* `tests/test_solver_options_and_gpu.py` (new): options reach the solver (coherent-state
  QFI 4.000 to 1e-7 only with them), padding gives identical results to a full-cutoff probe,
  the kappa ~ 10 solve runs with the step budget, and the GPU backend matches the CPU
  (skipped without qutip-cuquantum). CPU part ~2 min.

* `examples/radiation_pressure_qfi_gpu.py` (new): QFI vs frequency for coherent, squeezed-vacuum
  and Fock probes through `get_state_single_mode_rp`, cutoff ladder per point, GPU via
  `use_cuquantum()` when available and CPU otherwise; prints the lossless 8 Var(x) check.
  `--quick` runs three high frequencies as a CPU-friendly smoke test (~10 s); loss flags
  such as `--eta-ch 0.95` show the frequency dependence appear.

## Why

With the backend on, `get_state_single_mode_rp` and `calculate_qfi` run unchanged on the GPU
(QuTiP creates operators/states in the cuDensityMat data layer; `mesolve` uses the GPU
Verner-7 integrator). Two package gaps needed workarounds in the notebooks:

1. no way to pass solver settings: the QuTiP defaults give ~1e-2 errors in the central-
   difference QFI (4.009 vs 4.000 for a coherent state) and abort at kappa_ba ~ 10 on the
   2500-step budget;
2. the input state had to be built at exactly `N_basis`, and once the backend is on QuTiP can
   no longer create kets, so every probe at every cutoff had to be pre-built.

Measured on an H200 (qutip 5.3.1, qutip-cuquantum / cuquantum 26.9): GPU vs CPU agree to
1e-8 .. 1e-13 for squeezed, coherent, cat and Fock probes with channel loss, phase noise and
output loss; one QFI of the squeezed vacuum at kappa_ba = 9.53, eta_ch = 0.95 (three channel
solves) took 87 s at 1000 levels and 510 s at 2000 levels.

## How to apply and open the pull request

```bash
git clone https://github.com/shruti-jm/quantum-sensing.git
cd quantum-sensing
git checkout -b python-gpu-option
git apply /path/to/cuquantum-backend.patch        # or copy files/ over python/
git add python && git commit -m "Python package: solver_options, input-state padding, optional cuQuantum GPU backend"
git push -u origin python-gpu-option
```

then open the pull request on GitHub from that branch; `PR_DESCRIPTION.md` is the body.
If `git apply` reports a conflict because `dynamics.py` changed upstream since the vendored
copy, apply the three edits by hand from `files/`: they are small.

## Testing on the cluster (GPU)

From the patched clone, on a GPU node with the `backaction-support` environment (which has
qutip-cuquantum installed):

```bash
cd ~/quantum-sensing/python
PYTHONPATH=$PWD python -m pytest -q tests/test_solver_options_and_gpu.py
```

Expect `4 passed`; on a login node (no GPU) `3 passed, 1 skipped`.
