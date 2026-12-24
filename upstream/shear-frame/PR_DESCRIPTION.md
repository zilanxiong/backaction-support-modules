## Radiation-pressure channel: `frame="shear"` integration

Adds a second integration frame to `get_state_single_mode_rp`, leaving the default (`frame="lab"`)
untouched.

**The problem.** In the Fock basis the back-action term (κ_ba/2) x² shears the state, Var p grows by
κ_ba² Var x, and the cutoff needed grows with it: a 5-photon squeezed probe at 10 Hz (κ_ba ≈ 9.5)
needs thousands of levels. The cost grows as N^2.6, so these points take hours each on an H200 and
would make an optimiser over the band infeasible.

**The change.** `frame="shear"` integrates the same channel in the interaction picture of the shear,
ρ̃(t) = U(t)† ρ(t) U(t) with U(t) = exp(−i g t x²): the x² term leaves the Hamiltonian, the loss
operator becomes a − i g t (a + a†) (the commutator series stops after one term), and ε_p, Δ,
pn_ch and σ_p pick up their time-dependent forms (QuTiP `QobjEvo`). Output noise acts with the
operators frozen at t_final. The returned state is in the shear frame; `shear_unitary()` maps back
to the lab at small κ_ba. The QFI is identical in both frames, since they differ by a
parameter-independent unitary. The frame state never stretches, so ~200 levels converge every
point at every κ_ba, in seconds on a CPU.

**Tests** (`python/tests/test_shear_frame.py`, ~4 min CPU, 10 tests): agreement with the converged
lab frame at κ_ba ≈ 1 for loss / phase-noise / dephasing / quadrature-noise combinations to 2e-6;
lossless 8 Var(x) at κ_ba = 9.53 to 1e-7; the Gaussian closed form 4η/(1 + η(1−η)κ²) for a
coherent probe with output loss at κ_ba = 9.53 to 1e-6; the ε_p signal 4(1 + κ²/4) in both frames;
cutoff independence (160 vs 220 levels, 1e-5) at κ_ba = 9.53 with channel loss.

**Example.** `examples/radiation_pressure_qfi_gpu.py --frame shear --eta-ch 0.95` sweeps the full
10 Hz – 1 kHz band for three probes on a CPU in minutes.

**Note.** Parameters entering through time-dependent coefficients (ε_p, Δ, pn_ch, σ_p) want
`solver_options` with rtol ≈ 1e-12 under `calculate_qfi`'s central difference; ε_a is fine with
the usual 1e-10.
