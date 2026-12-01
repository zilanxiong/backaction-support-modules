## Python package: solver options, input-state padding, optional cuQuantum GPU backend

Adds a GPU option to the Python `quantum_sensing` package without changing any channel
code, mirroring what the Julia CUDA extension provides.

**`dynamics.py`**
- `get_state_single_mode(..., solver_options=None)`: forwarded as `options` to its `mesolve`
  calls, like `solver_kwargs` in the Julia port. Without it the QuTiP defaults give errors of
  order 1e-2 in the finite-difference QFI (4.009 instead of 4.000 for a coherent state) and the
  solve aborts at κ_ba ≈ 10 on the default 2500-step budget. Default `None`: behaviour unchanged.
- `_ensure_dm` zero-pads an input state to `N_basis` when it was built at a smaller cutoff
  (error if larger), so one probe serves a whole Fock-cutoff convergence ladder.

**`gpu.py`** (new): `use_cuquantum()` switches on `qutip-cuquantum` (QuTiP's plug-in for
cuDensityMat in NVIDIA's cuQuantum SDK). With it on, `get_state_single_mode_rp` and
`calculate_qfi` run as written on the GPU. Input states must be built before switching the
backend on, since the GPU data layer cannot hold kets; the docstring says so. Optional
dependency: `pip install "qutip-cuquantum[cuda12]"`.

**Tests** (`python/tests/test_solver_options_and_gpu.py`): options reach the solver, padding is
exact, the κ ≈ 10 solve runs, GPU matches CPU (skipped without a GPU).

**Validation on an NVIDIA H200** (qutip 5.3.1, cuquantum 26.9): GPU and CPU agree to 1e-8 … 1e-13
for squeezed, coherent, cat and Fock probes with channel loss, phase noise and output loss. One
QFI of the squeezed vacuum at κ_ba = 9.53 with η_ch = 0.95 (three channel solves): 87 s at 1000
levels, 510 s at 2000 levels.
