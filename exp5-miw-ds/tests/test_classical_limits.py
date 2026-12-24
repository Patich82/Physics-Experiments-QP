"""Pruebas de límites clásicos (N=1, hbar=0), aditividad del modelo nulo y dominio no relativista."""

from __future__ import annotations

import numpy as np

from physics.density import reconstruct_density_kde
from physics.initial_conditions import initialize_worlds_deterministic
from physics.integrators import integrate_velocity_verlet
from physics.metrics import additivity_error
from physics.miw_forces import harmonic_force, interworld_forces
from physics.miw_hamiltonian import harmonic_potential, interworld_potential


def test_n1_recovers_classical_free_and_harmonic_motion() -> None:
    # Movimiento libre clásico: x(t) = x0 + (p0/m)*t
    x0 = np.array([0.35])
    p0 = np.array([1.25])
    res_free = integrate_velocity_verlet(x0, p0, t_final=2.0, dt=0.01, hbar=1.0, m=1.0)
    assert np.isclose(res_free.x_traj[-1, 0], 0.35 + 1.25 * 2.0, rtol=1e-12, atol=1e-12)
    assert np.isclose(res_free.p_traj[-1, 0], 1.25, rtol=1e-12, atol=1e-12)
    assert res_free.max_energy_drift < 1e-14

    # Oscilador armónico clásico: x(t) = x0 * cos(omega*t)
    omega = 1.5
    x0_ho = np.array([1.2])
    p0_ho = np.array([0.0])
    res_ho = integrate_velocity_verlet(
        x0_ho,
        p0_ho,
        t_final=3.0,
        dt=0.001,
        hbar=1.0,
        m=1.0,
        v_ext=lambda x: harmonic_potential(x, m=1.0, omega=omega),
        f_ext=lambda x: harmonic_force(x, m=1.0, omega=omega),
    )
    x_exact = 1.2 * np.cos(omega * res_ho.t)
    assert np.max(np.abs(res_ho.x_traj[:, 0] - x_exact)) < 1e-5


def test_hbar_zero_eliminates_interaction() -> None:
    x = np.array([-2.0, -0.5, 0.2, 1.8])
    assert interworld_potential(x, hbar=0.0, m=1.0) == 0.0
    np.testing.assert_array_equal(interworld_forces(x, hbar=0.0, m=1.0), np.zeros_like(x))

    p0 = np.array([-0.5, 0.0, 0.3, 1.0])
    res = integrate_velocity_verlet(x, p0, t_final=1.5, dt=0.01, hbar=0.0, m=1.0)
    expected_final = x + p0 * 1.5
    np.testing.assert_allclose(res.x_traj[-1], expected_final, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.p_traj[-1], p0, rtol=1e-12, atol=1e-12)


def test_null_model_u_zero_reproduces_exact_classical_additivity() -> None:
    """Con U_N = 0 (hbar = 0) y p(0) = 0, las trayectorias son estacionarias y la densidad
    de la mezcla P^(12) reproduce exactamente la aditividad clásica 0.5*(P^(1) + P^(2))."""
    d = 4.0
    sigma = 0.5
    n_single = 80
    # Para C=12 con N_12 = 2*N_single y rendijas bien separadas, los cuantiles coinciden
    # con la unión de los cuantiles de C=1 y C=2.
    x0_1, p0_1 = initialize_worlds_deterministic(n_single, "1", d=d, sigma=sigma)
    x0_2, p0_2 = initialize_worlds_deterministic(n_single, "2", d=d, sigma=sigma)
    x0_12, p0_12 = initialize_worlds_deterministic(2 * n_single, "12", d=d, sigma=sigma)

    res_1 = integrate_velocity_verlet(x0_1, p0_1, t_final=1.0, dt=0.05, hbar=0.0, m=1.0)
    res_2 = integrate_velocity_verlet(x0_2, p0_2, t_final=1.0, dt=0.05, hbar=0.0, m=1.0)
    res_12 = integrate_velocity_verlet(x0_12, p0_12, t_final=1.0, dt=0.05, hbar=0.0, m=1.0)

    x_grid = np.linspace(-8.0, 8.0, 2001)
    h = 0.25
    rho_1 = reconstruct_density_kde(x_grid, res_1.x_traj[-1], h=h)
    rho_2 = reconstruct_density_kde(x_grid, res_2.x_traj[-1], h=h)
    rho_12 = reconstruct_density_kde(x_grid, res_12.x_traj[-1], h=h)

    a_err = additivity_error(x_grid, rho_12, rho_1, rho_2)
    # Con d/sigma = 8 el solapamiento gaussiano en x=0 es ~1e-8; A debe ser ~0
    assert a_err < 1e-6


def test_speed_exceeding_c_halts_run_and_marks_out_of_domain() -> None:
    x0 = np.array([-0.05, 0.05])
    p0 = np.array([0.0, 0.0])
    # Con q0 = 0.1, la velocidad asintótica es hbar/(2*m*q0) = 5.0; fijamos c_limit = 1.0
    res = integrate_velocity_verlet(
        x0,
        p0,
        t_final=1.0,
        dt=1e-4,
        hbar=1.0,
        m=1.0,
        c_limit=1.0,
    )
    assert res.status == "fuera del dominio de validez"
    assert res.max_speed_overall > 1.0
    assert res.n_steps_completed < res.params["n_steps"]
