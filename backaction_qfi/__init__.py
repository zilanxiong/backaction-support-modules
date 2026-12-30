"""Support modules for QFI studies under radiation-pressure back-action.

Built on top of the group's ``quantum_sensing`` package (vendored unmodified):
``probes`` (fixed probe states), ``optimised`` (the group's optimised states,
rotated onto the GW signal), ``solver`` (the package channel with tight ODE
tolerances), ``frame`` (moving-frame solver, exact at any kappa, with the
exact-derivative QFI), ``gaussian`` (covariance-matrix track), ``convergence``
(Fock-cutoff ladder), ``labframe`` (the package channel integrated in the lab frame on
NumPy or CuPy: the Python counterpart of the group's Julia CUDA extension), ``kraus``
(the package's shear-frame channel precomputed as Kraus operators, for optimisation),
``ansatz`` (the paper's state families as NumPy vectors), ``optimize`` (global + local QFI
optimisation on precomputed channels).  kappa_ba(Omega) itself is ``quantum_sensing.rp_kappa``.
"""

from .solver import SOLVER_OPTIONS, tight_solver, rp_channel, rp_qfi, rp_qfi_pure
from .probes import (coherent, squeezed, cat_even, cat, squeezed_cat, fock,
                     mean_photon_number, var_x, FAMILIES, make_probe)
from .gaussian import gaussian_channel, gaussian_qfi, homodyne_noise_spectrum, fd_squeeze_angle, strain_noise_from_qfi
from .optimised import load_probe, quarter_turn, rotate
from .frame import unsheared_channel, rp_qfi_unsheared, rp_qfi_unsheared_exact
from .labframe import rp_qfi_labframe, channel_labframe, LabFrameChannel
from .convergence import (
    ConvergenceResult, converge, converged_qfi, tail_population, suggested_cutoff,
)
from .kraus import KrausChannel, precompute_channel, kraus_from_pairs, qfi_generator, derivative_factor
from .ansatz import build_state, bounds, mean_photon, squeezed_vacuum, FAMILIES as STATE_FAMILIES
from .optimize import optimize, grow_components, Objective

__all__ = [
    "SOLVER_OPTIONS", "tight_solver", "rp_channel", "rp_qfi", "rp_qfi_pure",
    "coherent", "squeezed", "cat_even", "cat", "squeezed_cat", "fock", "mean_photon_number", "var_x",
    "FAMILIES", "make_probe",
    "ConvergenceResult", "converge", "converged_qfi", "tail_population", "suggested_cutoff",
    "gaussian_channel", "gaussian_qfi", "homodyne_noise_spectrum", "fd_squeeze_angle", "strain_noise_from_qfi",
    "load_probe", "quarter_turn", "rotate", "unsheared_channel", "rp_qfi_unsheared", "rp_qfi_unsheared_exact",
    "rp_qfi_labframe", "channel_labframe", "LabFrameChannel",
    "KrausChannel", "precompute_channel", "kraus_from_pairs", "qfi_generator", "derivative_factor",
    "build_state", "bounds", "mean_photon", "squeezed_vacuum", "STATE_FAMILIES",
    "optimize", "grow_components", "Objective",
]
