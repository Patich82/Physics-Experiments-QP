"""Automated physics & numerical audit suite for the MERIDU 2D simulator."""

from __future__ import annotations

import numpy as np
import pytest

from physics.ray_solver import (
    compute_dynamic_t_max,
    run_feynman_experiment,
    run_single_configuration,
)
from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    compile_fields,
    compile_hamiltonian_rhs,
    get_latex_equations,
    group_velocity_ratio,
)


def test_lorentzian_limit_group_velocity():
    """Audit 1: In the Lorentzian limit (k << Lambda * c_s), v_g(k) / c_s == 1.0 within < 1%."""
    params = dict(DEFAULT_PARAMS, c0=1.5, Lambda=50.0, v_z0=0.0, v_x0=0.0)
    rhs_fn = compile_hamiltonian_rhs(params)
    fields_fn = compile_fields(params)

    # Evaluate far from the wall (z = -10.0) where c_s(x, z) -> c0 and v_s -> 0
    k_values = np.array([0.05, 0.2, 0.5, 1.0, 2.0])  # k / (Lambda * c0) <= 0.027 << 1
    x = np.zeros_like(k_values)
    z = np.full_like(k_values, -10.0)
    kx = np.zeros_like(k_values)
    kz = k_values

    dx_dt, dz_dt, _, _ = rhs_fn(x, z, kx, kz)
    _, cs_local, vsx_local, vsz_local = fields_fn(x, z)

    vg_comoving = np.hypot(dx_dt - vsx_local, dz_dt - vsz_local)
    ratio_from_rhs = vg_comoving / cs_local
    ratio_analytic = group_velocity_ratio(k_values, cs_local, params["Lambda"])

    assert np.allclose(ratio_from_rhs, ratio_analytic, rtol=1e-12, atol=1e-12)
    assert np.all(np.abs(ratio_from_rhs - 1.0) < 0.01), (
        f"Expected v_g/c_s within 1% of 1.0 in Lorentzian limit, got {ratio_from_rhs}"
    )


def test_uv_superluminal_regime_monotonic_and_deterministic():
    """Audit 2: In the UV regime (k > Lambda * c_s), v_g(k) / c_s > 1.0 monotonically & deterministically."""
    params = dict(DEFAULT_PARAMS, c0=1.2, Lambda=2.0, v_z0=0.0, v_x0=0.0)
    rhs_fn = compile_hamiltonian_rhs(params)
    fields_fn = compile_fields(params)

    k_crit = params["Lambda"] * params["c0"]
    k_values = np.linspace(1.2 * k_crit, 8.0 * k_crit, 25)
    x = np.zeros_like(k_values)
    z = np.full_like(k_values, -10.0)
    kx = 0.3 * k_values
    kz = np.sqrt(k_values**2 - kx**2)

    dx1, dz1, _, _ = rhs_fn(x, z, kx, kz)
    dx2, dz2, _, _ = rhs_fn(x, z, kx, kz)
    _, cs_local, vsx_local, vsz_local = fields_fn(x, z)

    ratio_1 = np.hypot(dx1 - vsx_local, dz1 - vsz_local) / cs_local
    ratio_2 = np.hypot(dx2 - vsx_local, dz2 - vsz_local) / cs_local

    # Strictly superluminal
    assert np.all(ratio_1 > 1.0), f"Expected v_g/c_s > 1.0 in UV regime, got {ratio_1}"
    # Strictly monotonic increase with k
    assert np.all(np.diff(ratio_1) > 0.0), "Expected v_g/c_s to increase monotonically with k"
    # Deterministic bit-exact repeatability
    assert np.array_equal(ratio_1, ratio_2), "UV group velocity evaluation must be deterministic"


@pytest.mark.parametrize(
    "k0,Lambda",
    [
        (1.0, 20.0),  # Lorentzian regime
        (6.0, 2.5),   # UV superluminal regime
    ],
)
def test_omega_conservation_along_trajectories(k0: float, Lambda: float):
    """Audit 3: In a stationary medium (d_omega/dt = 0), omega(t) is conserved with rel error < 1e-4."""
    params = dict(DEFAULT_PARAMS, Lambda=Lambda)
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


def test_feynman_switching_symmetry_and_normalization():
    """Audit 4: P1(x) and P2(x) are symmetric about x=0, and C12 is normalized and non-empty."""
    res = run_feynman_experiment(
        params=DEFAULT_PARAMS,
        n_rays=201,
        k0=2.0,
        z0=-4.0,
        z_screen=6.0,
        theta_max=0.65,
        n_bins=61,
    )

    dx = float(res.x_edges[1] - res.x_edges[0])

    # Non-empty click distributions
    assert res.trajectories["C1"].x_hits.size > 0, "C1 produced no screen clicks"
    assert res.trajectories["C2"].x_hits.size > 0, "C2 produced no screen clicks"
    assert res.trajectories["C12"].x_hits.size > 0, "C12 produced no screen clicks"

    # Normalization check: integral P(x) dx == 1.0
    assert np.isclose(np.sum(res.P1) * dx, 1.0, rtol=1e-6)
    assert np.isclose(np.sum(res.P2) * dx, 1.0, rtol=1e-6)
    assert np.isclose(np.sum(res.P12) * dx, 1.0, rtol=1e-6)
    assert np.isclose(np.sum(res.P_classical) * dx, 1.0, rtol=1e-6)

    # Exact mirror symmetry between C1 and C2 about x = 0
    assert np.allclose(res.P1, res.P2[::-1], rtol=1e-5, atol=1e-6), (
        "P1(x) and P2(-x) must be symmetric with respect to x = 0"
    )
    mean_x1 = float(np.mean(res.trajectories["C1"].x_hits))
    mean_x2 = float(np.mean(res.trajectories["C2"].x_hits))
    assert mean_x1 < 0.0 < mean_x2
    assert np.isclose(mean_x1, -mean_x2, rtol=1e-4, atol=1e-5)

    # Classical sum consistency
    assert np.allclose(res.P1_plus_P2, res.P1 + res.P2)
    assert res.vg_over_cs >= 1.0


def test_latex_export_and_pcsft_threshold_and_dynamic_horizon():
    """Verify symbolic LaTeX export, PCSFT energy threshold gating, and dynamic t_max scaling."""
    latex_eqs = get_latex_equations(DEFAULT_PARAMS)
    for key in ("dispersion", "dx_dt", "dz_dt", "dkx_dt", "dkz_dt", "c_s", "v_sx", "v_sz", "params"):
        assert key in latex_eqs and isinstance(latex_eqs[key], str) and len(latex_eqs[key]) > 0

    # Dynamic horizon shrinks when UV group velocity increases
    t_lorentz = compute_dynamic_t_max(-4.0, 6.0, k0=0.5, params=dict(DEFAULT_PARAMS, Lambda=50.0))
    t_uv = compute_dynamic_t_max(-4.0, 6.0, k0=10.0, params=dict(DEFAULT_PARAMS, Lambda=2.0))
    assert t_uv < t_lorentz

    # High PCSFT threshold suppresses all clicks cleanly
    res_high_th = run_single_configuration("C12", n_rays=51, k0=2.0, E_th=1e6)
    assert res_high_th.x_hits.size == 0
    assert np.all(res_high_th.prob_density == 0.0)
