"""
Quantum state dynamics helpers for sensing — Python port of julia_code/DynamicsHelper.jl (CPU).

Provides MZI Heisenberg-picture evolution, two-arm evolution, single-mode evolution,
and beam-splitter transformations, all using QuTiP mesolve with identical physics
to the Julia CPU module.
"""

import numpy as np
import qutip as qt

from .conversions import loss_to_kappa, phirms_to_chi, ba_to_g


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_dm(state, N_basis=None):
    """Convert ket -> density matrix if needed.

    With ``N_basis`` given, a state built at a smaller cutoff is zero-padded to
    ``N_basis`` levels (its support is unchanged; the channel gets room to spread
    into), so one probe can be reused across a Fock-cutoff convergence ladder. A
    state with more levels than ``N_basis`` raises instead of being truncated.
    """
    n = state.shape[0]
    if N_basis is not None and n != N_basis:
        if n > N_basis:
            raise ValueError(f"state has {n} levels but N_basis={N_basis}; build it at <= N_basis")
        pad = ((0, N_basis - n), (0, 0)) if state.isket else ((0, N_basis - n), (0, N_basis - n))
        state = qt.Qobj(np.pad(state.full(), pad))
    if state.isket:
        return qt.ket2dm(state)
    return state


def _apply_noise_stage(rho, eta_vals, pn_vals, ops, n_ops):
    """Apply a loss + dephasing noise stage via mesolve (matches Julia helper)."""
    c_ops = []
    t_stage = 1.0

    for i, eta in enumerate(eta_vals):
        if eta < 1.0:
            kappa = loss_to_kappa(1 - eta, t_stage)
            c_ops.append(np.sqrt(kappa) * ops[i])

    for i, pn in enumerate(pn_vals):
        if pn > 0.0:
            chi = phirms_to_chi(pn, t_stage)
            c_ops.append(np.sqrt(chi) * n_ops[i])

    if len(c_ops) == 0:
        return rho

    H_zero = 0 * ops[0].dag() * ops[0]
    res = qt.mesolve(H_zero, rho, [0, t_stage], c_ops)
    return res.states[-1]


# ---------------------------------------------------------------------------
# MZI Heisenberg-picture evolution  (Julia: get_state_mzi_heis)
# ---------------------------------------------------------------------------

def get_state_mzi_heis(
    *,
    Delta=0.0,
    epsilon_a=0.0,
    epsilon_p=0.0,
    eta_arms=(1.0, 1.0),
    pn_arms=(0.0, 0.0),
    eta_in=(1.0, 1.0),
    pn_in=(0.0, 0.0),
    eta_out=(1.0, 1.0),
    pn_out=(0.0, 0.0),
    t_final=1.0,
    rho=None,
    N_basis=20,
    sensing_mode="single",
):
    """
    Mach-Zehnder interferometer in the Heisenberg picture.

    The density matrix stays in the input common and differential (C, D) basis.
    Beam splitters are encoded as operator transformations:
        a_A = (a_C + a_D)/sqrt(2)   (arm A)
        a_B = (a_C - a_D)/sqrt(2)   (arm B)

    Evolution stages:
        1. Input noise  (Lindblads on C, D)
        2. Arm dynamics (H + Lindblads in A, B basis)
        3. Output noise (Lindblads on C, D)
    """
    # --- IO-basis operators ---
    aC = qt.tensor(qt.destroy(N_basis), qt.qeye(N_basis))
    aD = qt.tensor(qt.qeye(N_basis), qt.destroy(N_basis))
    NC = aC.dag() * aC
    ND = aD.dag() * aD

    # --- Arm-basis operators ---
    aA = (aC + aD) / np.sqrt(2)
    aB = (aC - aD) / np.sqrt(2)
    NA = aA.dag() * aA
    NB = aB.dag() * aB

    # --- Input state ---
    if rho is None:
        psi_vac = qt.tensor(qt.fock(N_basis, 0), qt.fock(N_basis, 0))
        rho_dm = qt.ket2dm(psi_vac)
    else:
        rho_dm = _ensure_dm(rho)

    # --- Stage 1: Input noise (C, D) ---
    rho_dm = _apply_noise_stage(rho_dm, eta_in, pn_in, [aC, aD], [NC, ND])

    # --- Stage 2: Arm dynamics ---
    if sensing_mode == "single":
        H = (Delta * NA
             + epsilon_a * (aA.dag() + aA)
             + 1j * epsilon_p * (aA.dag() - aA))
    elif sensing_mode == "differential":
        H = (Delta * (NA - NB)
             + epsilon_a * ((aA.dag() + aA) - (aB.dag() + aB))
             + 1j * epsilon_p * ((aA.dag() - aA) - (aB.dag() - aB)))
    else:
        raise ValueError("sensing_mode must be 'single' or 'differential'")

    L_arms = []
    if eta_arms[0] < 1.0:
        kappaA = loss_to_kappa(1 - eta_arms[0], t_final)
        L_arms.append(np.sqrt(kappaA) * aA)
    if eta_arms[1] < 1.0:
        kappaB = loss_to_kappa(1 - eta_arms[1], t_final)
        L_arms.append(np.sqrt(kappaB) * aB)
    if pn_arms[0] > 0.0:
        chiA = phirms_to_chi(pn_arms[0], t_final)
        L_arms.append(np.sqrt(chiA) * NA)
    if pn_arms[1] > 0.0:
        chiB = phirms_to_chi(pn_arms[1], t_final)
        L_arms.append(np.sqrt(chiB) * NB)

    res_arms = qt.mesolve(H, rho_dm, np.linspace(0, t_final, 2), L_arms)
    rho_dm = res_arms.states[-1]

    # --- Stage 3: Output noise (C, D) ---
    rho_dm = _apply_noise_stage(rho_dm, eta_out, pn_out, [aC, aD], [NC, ND])

    return rho_dm


# ---------------------------------------------------------------------------
# Two-arm (direct arm basis) evolution  (Julia: get_state_arms)
# ---------------------------------------------------------------------------

def get_state_arms(
    *,
    Delta=0.0,
    eta_x=1.0,
    eta_y=1.0,
    pn_x=0.0,
    pn_y=0.0,
    t_final=1.0,
    N_basis=20,
    rho_x=None,
    rho_y=None,
    rho=None,
):
    """
    Two-arm interferometer: sensing on X arm, then loss + dephasing on both.
    """
    # Input state
    if rho is None:
        rho_x0 = rho_x if rho_x is not None else qt.coherent(N_basis, 1.0)
        rho_y0 = rho_y if rho_y is not None else qt.fock(N_basis, 0)
        rho0 = qt.tensor(rho_x0, rho_y0)
    else:
        rho0 = rho

    rho0 = _ensure_dm(rho0)

    # Operators
    ax = qt.tensor(qt.destroy(N_basis), qt.qeye(N_basis))
    ay = qt.tensor(qt.qeye(N_basis), qt.destroy(N_basis))

    # Sensing
    H = Delta * ax.dag() * ax
    t_list = [0.0, t_final]
    result = qt.mesolve(H, rho0, t_list, [])
    rho_sensed = result.states[-1]

    # Loss and dephasing
    c_ops = []
    if eta_x < 1.0:
        kappa_x = loss_to_kappa(1 - eta_x)
        c_ops.append(np.sqrt(kappa_x) * ax)
    if eta_y < 1.0:
        kappa_y = loss_to_kappa(1 - eta_y)
        c_ops.append(np.sqrt(kappa_y) * ay)
    if pn_x > 0.0:
        chi_x = phirms_to_chi(pn_x)
        c_ops.append(np.sqrt(chi_x) * ax.dag() * ax)
    if pn_y > 0.0:
        chi_y = phirms_to_chi(pn_y)
        c_ops.append(np.sqrt(chi_y) * ay.dag() * ay)

    if len(c_ops) > 0:
        H1 = 0 * ax.dag() * ax
        result1 = qt.mesolve(H1, rho_sensed, t_list, c_ops)
        return result1.states[-1]

    return rho_sensed


# ---------------------------------------------------------------------------
# Single-mode evolution  (Julia: get_state_single_mode)
# ---------------------------------------------------------------------------

def get_state_single_mode(
    *,
    Delta=0.0,
    epsilon_a=0.0,
    epsilon_p=0.0,
    eta_in=1.0,
    eta_ch=1.0,
    eta_out=1.0,
    pn_in=0.0,
    pn_ch=0.0,
    pn_out=0.0,
    sigma_a=0.0,
    sigma_p=0.0,
    t_final=1.0,
    N_basis=20,
    rho=None,
    H_extra=None,
    solver_options=None,
):
    """
    Single-mode channel with 3-stage noise pipeline:
        1. Input noise   (eta_in, pn_in)
        2. Sensing channel  (H + channel loss/dephasing/amplitude/phase noise)
        3. Output noise  (eta_out, pn_out)

    Mirrors Julia DynamicsHelper.get_state_single_mode exactly.

    solver_options : dict or None
        Forwarded as ``options`` to every ``qt.mesolve`` call (the Julia port's
        ``solver_kwargs``). QuTiP's defaults (atol 1e-8, rtol 1e-6, nsteps 2500)
        are too loose for calculate_qfi's central difference (step 1e-5) and too
        small a step budget under strong back-action (kappa_ba ~ 10);
        ``dict(atol=1e-12, rtol=1e-10, nsteps=1_000_000)`` is a safe choice.
    rho may be built at a smaller cutoff than N_basis; it is zero-padded.
    """
    opts = {} if solver_options is None else {"options": solver_options}
    # Default state
    if rho is None:
        rho0 = qt.ket2dm(qt.coherent(N_basis, 1.0))
    else:
        rho0 = _ensure_dm(rho, N_basis)

    a = qt.destroy(N_basis)
    n_op = a.dag() * a

    # --- Stage 1: Input noise ---
    L_in = []
    t_in = 1.0
    if eta_in < 1.0:
        kappa_in = loss_to_kappa(1 - eta_in)
        L_in.append(np.sqrt(kappa_in) * a)
    if pn_in > 0.0:
        chi_in = phirms_to_chi(pn_in)
        L_in.append(np.sqrt(chi_in) * n_op)

    if len(L_in) == 0:
        rho1 = rho0
    else:
        H_zero = 0 * n_op
        res_in = qt.mesolve(H_zero, rho0, [0, t_in], L_in, **opts)
        rho1 = res_in.states[-1]

    # --- Stage 2: Sensing channel ---
    H = Delta * n_op + epsilon_a * (a.dag() + a) + 1j * epsilon_p * (a.dag() - a)
    if H_extra is not None:
        H = H + H_extra

    L_ch = []
    if eta_ch < 1.0:
        kappa = loss_to_kappa(1 - eta_ch)
        L_ch.append(np.sqrt(kappa) * a)
    if pn_ch > 0.0:
        chi = phirms_to_chi(pn_ch)
        L_ch.append(np.sqrt(chi) * n_op)
    if sigma_a > 0.0:
        L_ch.append(np.sqrt(sigma_a) * (a.dag() + a))
    if sigma_p > 0.0:
        L_ch.append(1j * np.sqrt(sigma_p) * (a.dag() - a))

    res_ch = qt.mesolve(H, rho1, [0.0, t_final], L_ch, **opts)
    rho_sensed = res_ch.states[-1]

    # --- Stage 3: Output noise ---
    L_out = []
    t_out = 1.0
    if eta_out < 1.0:
        kappa_out = loss_to_kappa(1 - eta_out)
        L_out.append(np.sqrt(kappa_out) * a)
    if pn_out > 0.0:
        chi_out = phirms_to_chi(pn_out)
        L_out.append(np.sqrt(chi_out) * n_op)

    if len(L_out) == 0:
        return rho_sensed

    H_zero = 0 * n_op
    res_out = qt.mesolve(H_zero, rho_sensed, [0, t_out], L_out, **opts)
    return res_out.states[-1]


# ---------------------------------------------------------------------------
# Beam splitter  (Julia: apply_bs)
# ---------------------------------------------------------------------------

def get_state_single_mode_rp(*, kappa_ba=0.0, t_final=1.0, N_basis=20, frame="lab", **kwargs):
    """Single-mode channel with radiation-pressure back-action:
    H_BA = ba_to_g(kappa_ba, t_final) * x^2, x = (a + a†)/√2, i.e. the
    ponderomotive shear b2 = a2 - kappa_ba a1. The GW-frame signal is the
    epsilon_a term (phase-quadrature displacement), which commutes with H_BA.

    Calibrate kappa_ba with  (KLMTV free-mass gain; aLIGO-like defaults give
    kappa_ba ~ 1 at Omega ~ 2*pi*30 Hz for current LIGO). Mirrors Julia
    QuantumSensing.get_state_single_mode_rp.

    frame : "lab" (default) or "shear"
        "lab" integrates in the Fock basis as is. The shear stretches the state
        (Var p grows by kappa_ba^2 Var x), so the cutoff needed grows with kappa_ba:
        thousands of levels for a 5-photon squeezed probe at kappa_ba ~ 10.
        "shear" integrates in the frame moving with the shear (the interaction
        picture of H_BA): the same channel, exactly, with ~200 levels at any
        kappa_ba. The returned state is expressed in that frame; the lab state is
        U rho U† with U = shear_unitary(kappa_ba, N_basis, t_final). Any quantity
        invariant under a parameter-independent unitary, the QFI in particular, is
        the same in both frames. See _get_state_single_mode_rp_shear.
    """
    if frame == "shear":
        return _get_state_single_mode_rp_shear(kappa_ba=kappa_ba, t_final=t_final, N_basis=N_basis, **kwargs)
    if frame != "lab":
        raise ValueError(f"frame must be 'lab' or 'shear', got {frame!r}")
    a = qt.destroy(N_basis)
    x2 = (a + a.dag()) ** 2 / 2
    return get_state_single_mode(
        H_extra=ba_to_g(kappa_ba, t_final) * x2,
        t_final=t_final, N_basis=N_basis, **kwargs)


def shear_unitary(kappa_ba, N_basis, t_final=1.0):
    """U = exp(-i g t_final x^2), g = ba_to_g(kappa_ba, t_final): maps a shear-frame state
    back to the lab frame, rho_lab = U rho_frame U†. (Only meaningful when N_basis also
    holds the lab-frame state, i.e. at small kappa_ba.)"""
    a = qt.destroy(N_basis)
    x2 = (a + a.dag()) ** 2 / 2
    return (-1j * ba_to_g(kappa_ba, t_final) * t_final * x2).expm()


def _get_state_single_mode_rp_shear(
    *,
    kappa_ba=0.0,
    t_final=1.0,
    N_basis=20,
    Delta=0.0,
    epsilon_a=0.0,
    epsilon_p=0.0,
    eta_in=1.0,
    eta_ch=1.0,
    eta_out=1.0,
    pn_in=0.0,
    pn_ch=0.0,
    pn_out=0.0,
    sigma_a=0.0,
    sigma_p=0.0,
    rho=None,
    H_extra=None,
    solver_options=None,
):
    """The radiation-pressure channel integrated in the frame moving with the shear.

    With U(t) = exp(-i g t x^2), g = ba_to_g(kappa_ba, t_final), the frame state
    rho~(t) = U(t)† rho(t) U(t) obeys a Lindblad equation of the same form with every
    operator conjugated by U(t) and the shear term removed from the Hamiltonian:

        x   -> x                          (commutes with x^2)
        a   -> a - i g t (a + a†)         ([x^2, a] = -(a + a†); the series stops here)
        p   -> p - 2 g t x                (so i(a† - a) -> i(a† - a) - 2 g t (a + a†))
        n   -> n - (g t / 2){q, pq} + g^2 t^2 q^2,  q = a + a†, pq = i(a† - a)

    Stage 1 (input noise) precedes the shear and is unchanged. Stage 2 uses the
    time-dependent operators above with t running over [0, t_final]. Stage 3 (output
    noise) acts on the lab state at t_final, i.e. on the frame state with the
    operators frozen at t = t_final. The returned state is the frame state at the
    end of stage 3; its QFI for any of the channel parameters equals the lab-frame
    QFI, since the two differ by the parameter-independent unitary U(t_final).

    Why it is cheap: the frame state never acquires the shear's kappa_ba^2 Var(x)
    spread, so ~200 levels converge a 5-photon probe at kappa_ba ~ 10, where the lab
    frame needs thousands.

    Solver tolerances: for the epsilon_a signal, ``solver_options=dict(atol=1e-12,
    rtol=1e-10, nsteps=1_000_000)`` reproduces the lab frame to ~1e-7. Parameters that
    enter through the time-dependent coefficients (epsilon_p, Delta, pn_ch, sigma_p)
    want rtol ~1e-12 when calculate_qfi differentiates numerically; at ~200 levels that
    is still seconds per solve.
    """
    if H_extra is not None:
        raise ValueError("H_extra is not supported in the shear frame")
    opts = {} if solver_options is None else {"options": solver_options}
    rho0 = qt.ket2dm(qt.coherent(N_basis, 1.0)) if rho is None else _ensure_dm(rho, N_basis)

    a = qt.destroy(N_basis)
    n_op = a.dag() * a
    q = a + a.dag()                     # sqrt(2) x
    pq = 1j * (a.dag() - a)             # sqrt(2) p
    g = ba_to_g(kappa_ba, t_final)
    qpq = q * pq + pq * q
    q2 = q * q

    def a_t(t):          # U(t)† a U(t)
        return a - 1j * g * t * q

    def pq_t(t):         # U(t)† pq U(t)
        return pq - 2.0 * g * t * q

    def n_t(t):          # U(t)† n U(t)
        return n_op - 0.5 * g * t * qpq + g * g * t * t * q2

    # --- Stage 1: input noise (before the shear; identical to the lab frame) ---
    L_in = []
    if eta_in < 1.0:
        L_in.append(np.sqrt(loss_to_kappa(1 - eta_in)) * a)
    if pn_in > 0.0:
        L_in.append(np.sqrt(phirms_to_chi(pn_in)) * n_op)
    rho1 = rho0 if not L_in else qt.mesolve(0 * n_op, rho0, [0, 1.0], L_in, **opts).states[-1]

    # --- Stage 2: sensing, time-dependent operators in the frame ---
    # H~(t) = Delta n(t) + epsilon_a q + epsilon_p pq(t); the shear term is gone.
    H = qt.QobjEvo([Delta * n_op + epsilon_a * q + epsilon_p * pq,
                    [q, lambda t: -2.0 * g * t * epsilon_p],
                    [qpq, lambda t: -0.5 * g * t * Delta],
                    [q2, lambda t: g * g * t * t * Delta]])
    L_ch = []
    if eta_ch < 1.0:
        k = np.sqrt(loss_to_kappa(1 - eta_ch, t_final))
        L_ch.append(qt.QobjEvo([k * a, [k * q, lambda t: -1j * g * t]]))
    if pn_ch > 0.0:
        c = np.sqrt(phirms_to_chi(pn_ch, t_final))
        L_ch.append(qt.QobjEvo([c * n_op, [c * qpq, lambda t: -0.5 * g * t], [c * q2, lambda t: g * g * t * t]]))
    if sigma_a > 0.0:
        L_ch.append(np.sqrt(sigma_a) * q)
    if sigma_p > 0.0:
        s = np.sqrt(sigma_p)
        L_ch.append(qt.QobjEvo([s * pq, [s * q, lambda t: -2.0 * g * t]]))
    rho2 = qt.mesolve(H, rho1, [0.0, t_final], L_ch, **opts).states[-1]

    # --- Stage 3: output noise on the lab state at t_final = frame operators frozen at t_final ---
    L_out = []
    if eta_out < 1.0:
        L_out.append(np.sqrt(loss_to_kappa(1 - eta_out)) * a_t(t_final))
    if pn_out > 0.0:
        L_out.append(np.sqrt(phirms_to_chi(pn_out)) * n_t(t_final))
    if not L_out:
        return rho2
    return qt.mesolve(0 * n_op, rho2, [0, 1.0], L_out, **opts).states[-1]


def apply_bs(rho_in, N_basis, reverse=False, theta=np.pi / 4):
    """
    Apply a beam-splitter unitary U_BS = exp(theta (a_C^dag a_D - a_D^dag a_C)).

    Works on both kets and density matrices.
    """
    aC = qt.tensor(qt.destroy(N_basis), qt.qeye(N_basis))
    aD = qt.tensor(qt.qeye(N_basis), qt.destroy(N_basis))

    sign = -1 if reverse else 1
    G_BS = aC.dag() * aD - aD.dag() * aC
    U_BS = (sign * theta * G_BS).expm()

    if rho_in.isket:
        return U_BS * rho_in
    else:
        return U_BS * rho_in * U_BS.dag()
