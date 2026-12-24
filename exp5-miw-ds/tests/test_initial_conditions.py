"""Pruebas de inicialización determinista por cuantiles y normalización de densidades."""

from __future__ import annotations

import numpy as np
import pytest

from physics.initial_conditions import (
    initialize_worlds_deterministic,
    slit_cdf,
    verify_pdf_normalization,
)
from physics.integrators import integrate_velocity_verlet
from physics.miw_hamiltonian import minimum_separation


@pytest.mark.parametrize("config", ["1", "2", "12"])
def test_initial_densities_are_normalized(config: str) -> None:
    integral_val, err_est = verify_pdf_normalization(config=config, d=4.0, sigma=0.5)
    assert np.isclose(integral_val, 1.0, rtol=1e-10, atol=1e-10)
    assert err_est < 1e-10


@pytest.mark.parametrize("config", ["1", "2", "12"])
@pytest.mark.parametrize("n_worlds", [5, 41, 81])
def test_initial_positions_strictly_ordered_and_exact_quantiles(config: str, n_worlds: int) -> None:
    d, sigma = 4.0, 0.5
    x0, p0 = initialize_worlds_deterministic(n_worlds=n_worlds, config=config, d=d, sigma=sigma)

    assert x0.shape == (n_worlds,)
    assert p0.shape == (n_worlds,)
    assert np.all(p0 == 0.0)
    assert np.all(np.diff(x0) > 0.0)
    assert minimum_separation(x0) > 0.0

    # Comprobar que F_C(x_n(0)) == (n - 0.5)/N
    u_expected = (np.arange(1, n_worlds + 1, dtype=np.float64) - 0.5) / float(n_worlds)
    u_actual = slit_cdf(x0, config=config, d=d, sigma=sigma)
    np.testing.assert_allclose(u_actual, u_expected, rtol=1e-11, atol=1e-11)


def test_exact_deterministic_reproducibility() -> None:
    x0_a, p0_a = initialize_worlds_deterministic(41, "12", d=4.0, sigma=0.5)
    x0_b, p0_b = initialize_worlds_deterministic(41, "12", d=4.0, sigma=0.5)
    np.testing.assert_array_equal(x0_a, x0_b)
    np.testing.assert_array_equal(p0_a, p0_b)

    res_a = integrate_velocity_verlet(x0_a, p0_a, t_final=0.5, dt=0.002)
    res_b = integrate_velocity_verlet(x0_b, p0_b, t_final=0.5, dt=0.002)
    np.testing.assert_array_equal(res_a.x_traj, res_b.x_traj)
    np.testing.assert_array_equal(res_a.p_traj, res_b.p_traj)
    np.testing.assert_array_equal(res_a.energy, res_b.energy)
