"""Pruebas analíticas del sistema de dos mundos (N = 2)."""

from __future__ import annotations

import numpy as np

from physics.integrators import integrate_solve_ivp, integrate_velocity_verlet
from physics.metrics import two_world_analytical_separation
from physics.miw_forces import interworld_forces
from physics.miw_hamiltonian import interworld_potential


def test_two_worlds_potential_and_forces_analytical() -> None:
    hbar = 1.0
    m = 1.0
    x1, x2 = -0.4, 0.9
    q = x2 - x1
    x = np.array([x1, x2])

    u_num = interworld_potential(x, hbar=hbar, m=m)
    u_exact = (hbar ** 2) / (4.0 * m * (q ** 2))
    assert np.isclose(u_num, u_exact, rtol=1e-14, atol=1e-14)

    f_num = interworld_forces(x, hbar=hbar, m=m)
    f1_exact = -(hbar ** 2) / (2.0 * m * (q ** 3))
    f2_exact = +(hbar ** 2) / (2.0 * m * (q ** 3))

    assert np.isclose(f_num[0], f1_exact, rtol=1e-14, atol=1e-14)
    assert np.isclose(f_num[1], f2_exact, rtol=1e-14, atol=1e-14)
    assert abs(float(np.sum(f_num))) < 1e-14


def test_two_worlds_free_separation_matches_analytical_solution() -> None:
    """Verifica q(t) = sqrt(q0^2 + (hbar*t / (m*q0))^2) con Verlet y solve_ivp."""
    q0 = 0.8
    t_final = 3.0
    x0 = np.array([-0.5 * q0, +0.5 * q0])
    p0 = np.array([0.0, 0.0])

    res_verlet = integrate_velocity_verlet(x0, p0, t_final=t_final, dt=0.001, hbar=1.0, m=1.0)
    q_verlet = res_verlet.x_traj[:, 1] - res_verlet.x_traj[:, 0]
    q_exact_v = two_world_analytical_separation(res_verlet.t, q0=q0, hbar=1.0, m=1.0)
    max_err_verlet = float(np.max(np.abs(q_verlet - q_exact_v)))
    assert max_err_verlet < 1e-6

    # Centro de masa inmóvil
    x_cm = 0.5 * (res_verlet.x_traj[:, 0] + res_verlet.x_traj[:, 1])
    assert float(np.max(np.abs(x_cm))) < 1e-14

    # Comprobación independiente con solve_ivp
    t_eval = np.linspace(0.0, t_final, 101)
    res_ivp = integrate_solve_ivp(x0, p0, t_final=t_final, t_eval=t_eval, hbar=1.0, m=1.0)
    q_ivp = res_ivp.x_traj[:, 1] - res_ivp.x_traj[:, 0]
    q_exact_i = two_world_analytical_separation(res_ivp.t, q0=q0, hbar=1.0, m=1.0)
    max_err_ivp = float(np.max(np.abs(q_ivp - q_exact_i)))
    assert max_err_ivp < 1e-9
