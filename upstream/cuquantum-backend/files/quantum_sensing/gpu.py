"""Optional GPU execution of the channels through qutip-cuquantum (NVIDIA cuDensityMat).

The channel functions need no change. With the backend switched on, the operators they
build and the states they evolve live in QuTiP's ``cuDensity`` data layer and ``mesolve``
runs on the GPU with QuTiP's Verner-7 integrator; ``calculate_qfi`` / ``calculate_cfi``
pull the output back to the host for the eigendecomposition.

Install (CUDA 12 toolkit on the path)::

    pip install "qutip-cuquantum[cuda12]"

Usage::

    probes = {...}                       # build ALL input states first (see below)
    quantum_sensing.use_cuquantum()
    F = calculate_qfi(dynamics=get_state_single_mode_rp, param_type="epsilon_a",
                      rho=probes["squeezed"], N_basis=2000, kappa_ba=9.5, eta_ch=0.95,
                      solver_options=dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000))

Build input states before calling :func:`use_cuquantum`. Once the backend is the default
data type, every new ``Qobj`` is created in the GPU layer, which holds square operators and
density matrices but not kets ("Rectangular CuOperator are not supported"). States created
earlier stay in the Dense layer and are converted when the channel forms the density
matrix. ``get_state_single_mode`` zero-pads an input state to ``N_basis``, so one probe
built at a modest cutoff serves every cutoff of a convergence ladder.

Measured on an NVIDIA H200 (qutip 5.3.1, qutip-cuquantum with cuquantum 26.9): the GPU
and CPU results agree to 1e-8 .. 1e-13 for squeezed, coherent, cat and Fock probes with
channel loss, phase noise and output loss; one QFI of the squeezed vacuum at
kappa_ba = 9.53 with eta_ch = 0.95 (three channel solves) took 87 s at 1000 levels and
510 s at 2000 levels.
"""


def use_cuquantum(enable=True, ctx=None):
    """Switch the qutip-cuquantum backend on (``enable=True``) or restore QuTiP's CPU defaults.

    ``ctx`` is a ``cuquantum.densitymat.WorkStream``; one is created when omitted.
    Returns the WorkStream in use (None when disabling).
    """
    try:
        import qutip_cuquantum
    except ImportError as err:
        raise ImportError("qutip-cuquantum is not installed: pip install 'qutip-cuquantum[cuda12]'") from err
    if not enable:
        qutip_cuquantum.set_as_default(reverse=True)
        return None
    if ctx is None:
        from cuquantum.densitymat import WorkStream
        ctx = WorkStream()
    qutip_cuquantum.set_as_default(ctx)
    return ctx
