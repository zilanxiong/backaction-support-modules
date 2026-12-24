# Proposed change to `shruti-jm/quantum-sensing` (Python package): shear-frame integration

`shear-frame.patch` applies on top of the merged GPU pull request (branch `main` after
PR #3). `files/` holds the changed/added files in full.

## What it changes

* `dynamics.py`
  * `get_state_single_mode_rp(..., frame="lab")`: new keyword. `"lab"` (default) is the
    existing code path, unchanged. `"shear"` integrates the same channel in the frame moving
    with the shear (`_get_state_single_mode_rp_shear`): the x² term leaves the Hamiltonian,
    the loss operator becomes `a - i g t (a + a†)`, and epsilon_p / Delta / pn_ch / sigma_p
    pick up the corresponding time-dependent terms (QobjEvo). Stage 3 uses the operators
    frozen at t_final. The returned state is in the shear frame; the QFI is identical to the
    lab frame (they differ by a parameter-independent unitary).
  * `shear_unitary(kappa_ba, N_basis, t_final)`: U = exp(-i g t_final x²), to go back to the
    lab frame at small kappa_ba where the lab state fits the cutoff.
* `__init__.py`: exports `shear_unitary`.
* `tests/test_shear_frame.py` (new, ~4 min CPU): agreement with the converged lab frame at
  kappa_ba ~ 1 for loss, phase noise, dephasing and quadrature-noise combinations (2e-6);
  lossless 8 Var(x) at kappa_ba = 9.53 (1e-7); the Gaussian closed form
  4 eta / (1 + eta (1 - eta) kappa²) for a coherent probe with output loss at kappa_ba = 9.53
  (1e-6); the epsilon_p signal 4 (1 + kappa²/4) in both frames; 160 vs 220 levels agree to
  1e-5 at kappa_ba = 9.53 with channel loss; `shear_unitary` returns the lab state.
* `examples/radiation_pressure_qfi_gpu.py`: `--frame shear` (fixed 160-level ladder, CPU).

## Why

In the lab frame the shear stretches the state by ~kappa_ba Var(x)^(1/2): a 5-photon squeezed
probe at 10 Hz (kappa_ba = 9.5) needs thousands of levels, and the cost grows as N^2.6, so
single points cost hours on an H200 and an optimiser over such points is out of reach. In the
shear frame the state never stretches: ~200 levels converge every point at every frequency,
seconds per point on a CPU, identical results where both frames converge (e.g. squeezed probe,
kappa_ba 0.949, eta_ch 0.95: shear 35.952440 at 160/220/300 levels; lab 35.9439 at 160,
35.9524 at 320, 35.952440 at 480).

Numerical note: parameters entering through the time-dependent coefficients (epsilon_p, Delta,
pn_ch, sigma_p) want `solver_options` with rtol ~1e-12 when `calculate_qfi` differentiates
numerically (rtol 1e-10 leaves ~4e-5; the lab frame does not have this sensitivity). For the
epsilon_a signal the usual atol 1e-12 / rtol 1e-10 reproduces the lab frame to ~1e-7.

## Apply

```bash
cd quantum-sensing && git checkout main && git pull && git checkout -b shear-frame
git apply /path/to/shear-frame.patch
cd python && PYTHONPATH=$PWD python -m pytest -q tests/test_shear_frame.py     # 10 passed, ~4 min
git add python && git commit -m "Radiation-pressure channel: frame='shear' integration (same channel, ~200 levels at any kappa_ba)"
git push -u origin shear-frame
```
