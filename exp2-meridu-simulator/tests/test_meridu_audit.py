"""Automated mathematical and numerical consistency audit for MERIDU 2D v2.

NOTE: These tests audit mathematical and numerical software consistency
(Bogoliubov dimensional dispersion limits, comoving vs laboratory frame
separation, trivial additive limit, omega conservation, mirror symmetry,
and N -> 2N KDE convergence). They do NOT constitute universal physical
validation of any foundational model.
"""

from __future__ import annotations

import numpy as np
import pytest

from physics.ray_solver import (
    compute_dynamic_t_max,
    run_feynman_experiment,
    run_n_convergence_study,
    run_single_configuration,
)
from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    coherence_length,
    comoving_group_velocity_ratio,
    compile_fields,
    compile_hamiltonian_rhs,
    get_latex_equations,
)


# ---------------------------------------------------------------------------
# 1. Low-momentum limit in the comoving frame (xi * k0 <= 1e-2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "v_z0,v_x0",
    [
        (0.0, 0.0),    # Zero background flow: v_s = 0
        (0.35, 0.20),  # Non-zero background flow: v_s != 0
    ],
)
def test_low_momentum_comoving_limit(v_z0: float, v_x0: float):
    """For xi * k0 <= 1e-2, verify | |v_g - v_s| / c_s - 1 | < 1e-3 for v_s = 0 and v_s != 0."""
    c0 = 1.4
    alpha_B = 0.005
    params = dict(DEFAULT_PARAMS, c0=c0, alpha_B=alpha_B, v_z0=v_z0, v_x0=v_x0)
    rhs_fn = compile_hamiltonian_rhs(params)
    fields_fn = compile_fields(params)

    # Evaluate both far from wall and inside the modulated slit region (where v_sx != 0)
    pts_x = np.array([0.0, -0.8, 0.8, 0.0])
    pts_z = np.array([-8.0, 0.0, 0.0, 0.2])
    _, cs_local, vsx_local, vsz_local = fields_fn(pts_x, pts_z)

    xi_local = coherence_length(alpha_B, cs_local)
    # Choose k0 so xi * k0 <= 1e-2 at every test point
    k0 = 0.008 / np.max(xi_local)
    assert np.all(xi_local * k0 <= 1e-2)

    kx = 0.3 * k0 * np.ones_like(pts_x)
    kz = np.sqrt(k0**2 - kx**2)

    dx_dt, dz_dt, _, _ = rhs_fn(pts_x, pts_z, kx, kz)
    vg_comoving = np.hypot(dx_dt - vsx_local, dz_dt - vsz_local)
    ratio = vg_comoving / cs_local

    # Analytic comoving ratio must match RHS identically
    ratio_analytic = comoving_group_velocity_ratio(k0, cs_local, alpha_B)
    assert np.allclose(ratio, ratio_analytic, rtol=1e-12, atol=1e-12)
    assert np.all(np.abs(ratio - 1.0) < 1e-3), (
        f"Low-momentum comoving limit violated (v_z0={v_z0}, v_x0={v_x0}): ratio={ratio}"
    )


# ---------------------------------------------------------------------------
# 2. High-momentum parabolic limit (xi * k0 >= 10)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "v_z0,v_x0",
    [
        (0.0, 0.0),
        (0.30, 0.15),
    ],
)
def test_high_momentum_parabolic_limit(v_z0: float, v_x0: float):
    """For xi * k0 >= 10, verify | |v_g - v_s| / (2 * alpha_B * k0) - 1 | < 2e-2."""
    c0 = 1.2
    alpha_B = 0.5
    params = dict(DEFAULT_PARAMS, c0=c0, alpha_B=alpha_B, v_z0=v_z0, v_x0=v_x0)
    rhs_fn = compile_hamiltonian_rhs(params)
    fields_fn = compile_fields(params)

    pts_x = np.array([0.0, -0.7, 0.7])
    pts_z = np.array([-8.0, 0.0, 0.1])
    _, cs_local, vsx_local, vsz_local = fields_fn(pts_x, pts_z)

    xi_local = coherence_length(alpha_B, cs_local)
    # Guarantee xi * k0 >= 10 everywhere
    k0 = 12.0 / np.min(xi_local)
    assert np.all(xi_local * k0 >= 10.0)

    kx = 0.4 * k0 * np.ones_like(pts_x)
    kz = np.sqrt(k0**2 - kx**2)

    dx_dt, dz_dt, _, _ = rhs_fn(pts_x, pts_z, kx, kz)
    vg_comoving = np.hypot(dx_dt - vsx_local, dz_dt - vsz_local)
    parabolic_ratio = vg_comoving / (2.0 * alpha_B * k0)

    assert np.all(np.abs(parabolic_ratio - 1.0) < 2e-2), (
        f"High-momentum parabolic limit violated: |v_g'|/(2*alpha_B*k0) = {parabolic_ratio}"
    )


# ---------------------------------------------------------------------------
# 3. Trivial Additive Limit (c_s = const, v_s = 0 => P12 == P1 + P2)
# ---------------------------------------------------------------------------
def test_trivial_additive_limit_uniform_medium():
    """With c_s(x, z) = const (Delta_c = 0) and v_s = 0, verify max|P12 - (P1 + P2)| < eps_num."""
    eps_num = 1e-10
    uniform_params = dict(
        DEFAULT_PARAMS,
        Delta_c=0.0,
        v_z0=0.0,
        v_x0=0.0,
        alpha_v=0.0,
    )
    res = run_feynman_experiment(
        params=uniform_params,
        n_rays=201,
        k0=2.0,
        z0=-4.0,
        z_screen=6.0,
        theta_max=0.65,
        kde_bandwidth="scott",
    )

    assert res.trajectories["C1"].x_hits.size > 0
    assert res.trajectories["C2"].x_hits.size > 0
    assert res.trajectories["C12"].x_hits.size == (
        res.trajectories["C1"].x_hits.size + res.trajectories["C2"].x_hits.size
    )

    max_diff_kde = float(np.max(np.abs(res.P12 - (res.P1 + res.P2))))
    max_diff_hist = float(np.max(np.abs(res.raw_H12 - (res.raw_H1 + res.raw_H2))))

    assert max_diff_kde < eps_num, f"KDE additive limit violated: max|Delta_12| = {max_diff_kde:.3e}"
    assert max_diff_hist < eps_num, f"Histogram additive limit violated: max|Delta_12| = {max_diff_hist:.3e}"


# ---------------------------------------------------------------------------
# 4. Conservation of omega(t) in stationary medium (< 1e-4)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "k0,alpha_B",
    [
        (1.0, 0.02),  # Low-momentum acoustic/Lorentzian regime
        (6.0, 0.45),  # High-momentum Bogoliubov UV regime
    ],
)
def test_omega_conservation_along_trajectories(k0: float, alpha_B: float):
    """In a stationary medium (d_omega/dt = 0), omega(t) is conserved with rel error < 1e-4."""
    params = dict(DEFAULT_PARAMS, alpha_B=alpha_B)
    res = run_single_configuration(
        "C12",
        params=params,
        n_rays=81,
        k0=k0,
        z0=-4.0,
        z_screen=6.0,
        n_time_steps=150,
    )
    assert res.max_omega_rel_err < 1e-4, (
        f"Energy omega(t) conservation violated: max rel error = {res.max_omega_rel_err:.3e}"
    )


# ---------------------------------------------------------------------------
# 5. Mirror symmetry, N -> 2N KDE convergence, and compact LaTeX check
# ---------------------------------------------------------------------------
def test_symmetry_convergence_and_compact_latex():
    """Verify mirror symmetry P1(x) == P2(-x), N -> 2N L2 convergence, and v2 LaTeX."""
    res = run_feynman_experiment(params=DEFAULT_PARAMS, n_rays=201, k0=2.0, kde_bandwidth="scott")
    assert np.allclose(res.P1, res.P2[::-1], rtol=1e-5, atol=1e-6)
    assert res.vg_comoving_over_cs >= 1.0
    assert res.vg_lab_over_cs > 0.0

    # N -> 2N convergence check
    conv = run_n_convergence_study(params=DEFAULT_PARAMS, n_rays=151, k0=2.0, kde_bandwidth="scott")
    assert np.isfinite(conv.l2_error) and conv.l2_error >= 0.0
    assert conv.relative_l2_error < 0.15, (
        f"Unexpectedly large N -> 2N KDE discrepancy: rel_l2 = {conv.relative_l2_error:.4f}"
    )

    # Compact LaTeX check: alpha_B present, legacy Lambda removed
    latex_eqs = get_latex_equations(DEFAULT_PARAMS)
    for key in ("dispersion", "coherence", "dx_dt", "dz_dt", "dkx_dt", "dkz_dt", "wall_barrier", "c_s", "v_sx", "v_sz", "params"):
        assert key in latex_eqs and len(latex_eqs[key]) > 0
    assert "Lambda" not in latex_eqs["dispersion"]
    assert "alpha_B" in latex_eqs["dispersion"]

    # Dynamic horizon shrinks as alpha_B increases (faster UV group velocity)
    t_low = compute_dynamic_t_max(-4.0, 6.0, k0=4.0, params=dict(DEFAULT_PARAMS, alpha_B=0.01))
    t_high = compute_dynamic_t_max(-4.0, 6.0, k0=4.0, params=dict(DEFAULT_PARAMS, alpha_B=0.50))
    assert t_high < t_low
