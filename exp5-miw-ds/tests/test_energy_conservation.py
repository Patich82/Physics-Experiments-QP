"""Pruebas de conservación de energía mediante barrido de dt y manejo de errores explícitos."""

from __future__ import annotations

import numpy as np
import pytest

from physics.initial_conditions import initialize_worlds_deterministic
from physics.integrators import integrate_solve_ivp, integrate_velocity_verlet
from physics.miw_hamiltonian import (
    NumericalInstabilityError,
    WorldCrossingError,
    interworld_potential,
)


def test_energy_conservation_dt_sweep_second_order_scaling() -> None:
    """Verifica la conservación de H_N mediante barrido de dt (sin tolerancia arbitraria).

    Velocity Verlet es de 2º orden: al reducir dt a la mitad, la deriva máxima de energía
    debe reducirse en un factor cercano a 4 (~dt^2) en el régimen asintótico.
    """
    x0, p0 = initialize_worlds_deterministic(n_worlds=21, config="12", d=4.0, sigma=0.5)
    t_final = 1.0
    dts = [0.008, 0.004, 0.002, 0.001]
    drifts = []

    for dt in dts:
        res = integrate_velocity_verlet(x0, p0, t_final=t_final, dt=dt, hbar=1.0, m=1.0)
        assert res.status == "ok"
        assert res.order_violations == 0
        drifts.append(res.max_energy_drift)

    # Cada reducción a la mitad de dt debe disminuir la deriva de energía
    for i in range(len(drifts) - 1):
        assert drifts[i + 1] < drifts[i]
        ratio = drifts[i] / drifts[i + 1]
        # Régimen O(dt^2): factor esperado cercano a 4
        assert ratio > 3.2, f"Escalado de deriva inesperado: {ratio:.3f} (drifts={drifts})"

    # Comparación independiente contra solve_ivp en el dt más fino
    res_fine = integrate_velocity_verlet(x0, p0, t_final=t_final, dt=dts[-1], hbar=1.0, m=1.0)
    res_ivp = integrate_solve_ivp(
        x0,
        p0,
        t_final=t_final,
        t_eval=np.array([0.0, t_final]),
        hbar=1.0,
        m=1.0,
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(res_fine.x_traj[-1], res_ivp.x_traj[-1], rtol=1e-5, atol=1e-5)


def test_nan_inf_and_crossing_emit_explicit_errors() -> None:
    # NaN en posiciones
    with pytest.raises(NumericalInstabilityError):
        interworld_potential(np.array([-1.0, np.nan, 1.0]))

    # Infinito en posiciones
    with pytest.raises(NumericalInstabilityError):
        interworld_potential(np.array([-1.0, np.inf]))

    # Mundos desordenados o coincidentes en condición inicial
    with pytest.raises(WorldCrossingError):
        interworld_potential(np.array([0.0, 0.0, 1.0]))

    with pytest.raises(WorldCrossingError):
        interworld_potential(np.array([1.0, 0.5]))

    # Cruce de mundos inducido por paso temporal deliberadamente excesivo
    x0 = np.array([-0.1, 0.1])
    p0 = np.array([10.0, -10.0])
    with pytest.raises(WorldCrossingError):
        integrate_velocity_verlet(x0, p0, t_final=0.5, dt=0.1, hbar=0.0, m=1.0)
