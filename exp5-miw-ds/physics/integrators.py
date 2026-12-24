"""Integradores temporales para la dinámica Hamiltoniana MIW.

- Integrador principal: Velocity Verlet (simpléctico de 2º orden).
- Integrador secundario independiente: scipy.integrate.solve_ivp (adaptativo).

Reglas:
- Sin función de onda.
- Cualquier NaN, infinito o cruce de mundos emite error explícito.
- Si se especifica c_limit (límite no relativista) y max|p/m| > c_limit, la corrida se detiene
  y queda marcada como "fuera del dominio de validez".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np
from scipy.integrate import solve_ivp

from physics.miw_forces import interworld_potential_and_forces, total_forces
from physics.miw_hamiltonian import (
    DEFAULT_HBAR,
    DEFAULT_MASS,
    UNITS_LABEL,
    NumericalInstabilityError,
    OutOfValidityDomainError,
    check_nonrelativistic_speeds,
    kinetic_energy,
    minimum_separation,
    total_hamiltonian,
    validate_momenta,
    validate_world_positions,
)


@dataclass
class SimulationResult:
    """Registro completo y reproducible de una corrida MIW."""

    t: np.ndarray
    x_traj: np.ndarray
    p_traj: np.ndarray
    energy: np.ndarray
    min_sep: np.ndarray
    max_speed: np.ndarray
    energy_initial: float
    max_energy_drift: float
    max_rel_energy_drift: float
    min_separation_overall: float
    max_speed_overall: float
    order_violations: int
    rejected_steps: int
    n_steps_completed: int
    runtime_s: float
    integrator: str
    params: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    status: str = "ok"
    status_message: str = "Corrida completada dentro del dominio no relativista."


def recommended_dt_for_n(n_worlds: int, sigma: float = 0.5) -> float:
    """Estima un paso temporal estable para Velocity Verlet en MIW 1D.

    Para C=1 (todos los N mundos en una gaussiana de anchura sigma), la separación
    mínima inicial es dx_min ~ sqrt(2*pi)*sigma / N, y la frecuencia máxima local
    escala como hbar / (m * dx_min^2). Se usa dt ~ 0.25 * dx_min^2 sin piso fijo.
    """
    dx_est = np.sqrt(2.0 * np.pi) * sigma / max(n_worlds, 2)
    dt_est = 0.25 * (dx_est ** 2)
    return float(min(0.005, dt_est))


def integrate_velocity_verlet(
    x0: np.ndarray,
    p0: np.ndarray,
    t_final: float,
    dt: float,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    v_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    f_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    save_every: int = 1,
    c_limit: Optional[float] = None,
    seed: Optional[int] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> SimulationResult:
    """Integra las ecuaciones de Hamilton MIW mediante Velocity Verlet."""
    if t_final < 0.0:
        raise ValueError("t_final debe ser >= 0.")
    if dt <= 0.0:
        raise ValueError("dt debe ser estrictamente positivo.")
    if save_every < 1:
        raise ValueError("save_every debe ser un entero >= 1.")

    x = validate_world_positions(x0).copy()
    n_worlds = x.size
    p = validate_momenta(p0, n_worlds).copy()

    n_steps = int(round(t_final / dt)) if t_final > 0.0 else 0
    if n_steps > 0:
        actual_dt = t_final / n_steps
    else:
        actual_dt = dt

    t_start = time.perf_counter()

    f_curr = total_forces(x, hbar=hbar, m=m, f_ext=f_ext)
    e0 = total_hamiltonian(x, p, hbar=hbar, m=m, v_ext=v_ext)
    min_sep_0 = minimum_separation(x)

    status = "ok"
    status_msg = "Corrida completada dentro del dominio no relativista."
    try:
        max_v_0 = check_nonrelativistic_speeds(p, m=m, c_limit=c_limit)
    except OutOfValidityDomainError as exc:
        max_v_0 = float(np.max(np.abs(p / m)))
        status = "fuera del dominio de validez"
        status_msg = str(exc)

    t_list = [0.0]
    x_list = [x.copy()]
    p_list = [p.copy()]
    e_list = [e0]
    sep_list = [min_sep_0]
    v_list = [max_v_0]

    max_drift = 0.0
    min_sep_overall = min_sep_0
    max_speed_overall = max_v_0
    completed_steps = 0

    if status == "ok":
        inv_m = 1.0 / m
        half_dt = 0.5 * actual_dt
        dt_over_m = actual_dt * inv_m
        for step in range(1, n_steps + 1):
            # Medio paso de momento
            p_half = p + half_dt * f_curr
            # Paso completo de posición
            x_next = x + dt_over_m * p_half
            # Validar orden estricto, calcular U_N, F_int y separación mínima en una pasada
            u_next, f_int_next, sep_curr = interworld_potential_and_forces(x_next, hbar=hbar, m=m)
            if f_ext is None:
                f_next = f_int_next
            else:
                f_e = np.asarray(f_ext(x_next), dtype=np.float64)
                if f_e.shape != x_next.shape or not np.all(np.isfinite(f_e)):
                    raise NumericalInstabilityError("Fuerza externa inválida o no finita.")
                f_next = f_e + f_int_next

            # Segundo medio paso de momento
            p_next = p_half + half_dt * f_next
            if not np.all(np.isfinite(p_next)):
                raise NumericalInstabilityError("Se detectaron valores no finitos en p.")

            x = x_next
            p = p_next
            f_curr = f_next
            completed_steps = step

            v_ext_val = 0.0 if v_ext is None else float(np.sum(v_ext(x)))
            e_curr = float(np.dot(p, p)) * (0.5 * inv_m) + v_ext_val + u_next
            drift = abs(e_curr - e0)
            if drift > max_drift:
                max_drift = drift

            if sep_curr < min_sep_overall:
                min_sep_overall = sep_curr

            v_curr = float(np.max(np.abs(p))) * inv_m
            if c_limit is not None and v_curr > c_limit:
                if v_curr > max_speed_overall:
                    max_speed_overall = v_curr
                t_list.append(step * actual_dt)
                x_list.append(x.copy())
                p_list.append(p.copy())
                e_list.append(e_curr)
                sep_list.append(sep_curr)
                v_list.append(v_curr)
                status = "fuera del dominio de validez"
                status_msg = (
                    f"fuera del dominio de validez: max|v| = {v_curr:.6e} supera c = {c_limit:.6e}."
                )
                break

            if v_curr > max_speed_overall:
                max_speed_overall = v_curr

            if (step % save_every == 0) or (step == n_steps):
                t_list.append(step * actual_dt)
                x_list.append(x.copy())
                p_list.append(p.copy())
                e_list.append(e_curr)
                sep_list.append(sep_curr)
                v_list.append(v_curr)

    runtime_s = time.perf_counter() - t_start
    rel_drift = max_drift / abs(e0) if abs(e0) > 1e-15 else max_drift

    params: Dict[str, Any] = {
        "n_worlds": n_worlds,
        "t_final": float(t_final),
        "dt_requested": float(dt),
        "dt_actual": float(actual_dt),
        "n_steps": n_steps,
        "save_every": int(save_every),
        "hbar": float(hbar),
        "m": float(m),
        "c_limit": c_limit,
        "units": UNITS_LABEL,
    }
    if extra_params:
        params.update(extra_params)

    return SimulationResult(
        t=np.array(t_list, dtype=np.float64),
        x_traj=np.array(x_list, dtype=np.float64),
        p_traj=np.array(p_list, dtype=np.float64),
        energy=np.array(e_list, dtype=np.float64),
        min_sep=np.array(sep_list, dtype=np.float64),
        max_speed=np.array(v_list, dtype=np.float64),
        energy_initial=float(e0),
        max_energy_drift=float(max_drift),
        max_rel_energy_drift=float(rel_drift),
        min_separation_overall=float(min_sep_overall),
        max_speed_overall=float(max_speed_overall),
        order_violations=0,
        rejected_steps=0,
        n_steps_completed=completed_steps,
        runtime_s=float(runtime_s),
        integrator="velocity_verlet",
        params=params,
        seed=seed,
        status=status,
        status_message=status_msg,
    )


def integrate_solve_ivp(
    x0: np.ndarray,
    p0: np.ndarray,
    t_final: float,
    t_eval: Optional[np.ndarray] = None,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    v_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    f_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    c_limit: Optional[float] = None,
    seed: Optional[int] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> SimulationResult:
    """Integrador adaptativo independiente usando scipy.integrate.solve_ivp."""
    if t_final < 0.0:
        raise ValueError("t_final debe ser >= 0.")
    x_init = validate_world_positions(x0).copy()
    n_worlds = x_init.size
    p_init = validate_momenta(p0, n_worlds).copy()

    if t_eval is None:
        t_eval = np.linspace(0.0, t_final, 101) if t_final > 0.0 else np.array([0.0])

    t_start = time.perf_counter()
    y0 = np.concatenate([x_init, p_init])

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        x_curr = validate_world_positions(y[:n_worlds])
        p_curr = validate_momenta(y[n_worlds:], n_worlds)
        dx_dt = p_curr / m
        dp_dt = total_forces(x_curr, hbar=hbar, m=m, f_ext=f_ext)
        return np.concatenate([dx_dt, dp_dt])

    sol = solve_ivp(
        rhs,
        t_span=(0.0, float(t_final)),
        y0=y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    runtime_s = time.perf_counter() - t_start

    if not sol.success:
        raise NumericalInstabilityError(f"solve_ivp falló: {sol.message}")

    x_traj = sol.y[:n_worlds, :].T
    p_traj = sol.y[n_worlds:, :].T
    n_times = sol.t.size

    energies = np.zeros(n_times, dtype=np.float64)
    min_seps = np.zeros(n_times, dtype=np.float64)
    max_speeds = np.zeros(n_times, dtype=np.float64)

    status = "ok"
    status_msg = "Corrida completada dentro del dominio no relativista."
    cut_idx = n_times

    for i in range(n_times):
        validate_world_positions(x_traj[i])
        validate_momenta(p_traj[i], n_worlds)
        energies[i] = total_hamiltonian(x_traj[i], p_traj[i], hbar=hbar, m=m, v_ext=v_ext)
        min_seps[i] = minimum_separation(x_traj[i])
        try:
            max_speeds[i] = check_nonrelativistic_speeds(p_traj[i], m=m, c_limit=c_limit)
        except OutOfValidityDomainError as exc:
            max_speeds[i] = float(np.max(np.abs(p_traj[i] / m)))
            status = "fuera del dominio de validez"
            status_msg = str(exc)
            cut_idx = i + 1
            break

    t_out = sol.t[:cut_idx]
    x_traj = x_traj[:cut_idx]
    p_traj = p_traj[:cut_idx]
    energies = energies[:cut_idx]
    min_seps = min_seps[:cut_idx]
    max_speeds = max_speeds[:cut_idx]

    e0 = float(energies[0])
    max_drift = float(np.max(np.abs(energies - e0)))
    rel_drift = max_drift / abs(e0) if abs(e0) > 1e-15 else max_drift

    params: Dict[str, Any] = {
        "n_worlds": n_worlds,
        "t_final": float(t_final),
        "method": method,
        "rtol": float(rtol),
        "atol": float(atol),
        "nfev": int(sol.nfev),
        "hbar": float(hbar),
        "m": float(m),
        "c_limit": c_limit,
        "units": UNITS_LABEL,
    }
    if extra_params:
        params.update(extra_params)

    return SimulationResult(
        t=t_out,
        x_traj=x_traj,
        p_traj=p_traj,
        energy=energies,
        min_sep=min_seps,
        max_speed=max_speeds,
        energy_initial=e0,
        max_energy_drift=max_drift,
        max_rel_energy_drift=float(rel_drift),
        min_separation_overall=float(np.min(min_seps)),
        max_speed_overall=float(np.max(max_speeds)),
        order_violations=0,
        rejected_steps=0,
        n_steps_completed=int(cut_idx - 1),
        runtime_s=float(runtime_s),
        integrator=f"solve_ivp_{method}",
        params=params,
        seed=seed,
        status=status,
        status_message=status_msg,
    )
