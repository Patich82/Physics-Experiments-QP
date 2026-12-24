"""Vectorized deterministic Hamiltonian ray solver for the MERIDU 2D simulator.

Integrates an ensemble of N rays in parallel via NumPy vectorization inside
``scipy.integrate.solve_ivp`` (RK45, rtol=1e-6, atol=1e-8) without multiprocessing.
Implements dynamic time-horizon sizing, C-infinity wall transmission filtering,
PCSFT energy-threshold click detection at z = D, and Feynman C1/C2/C12 switching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    compile_dispersion,
    compile_fields,
    compile_hamiltonian_rhs,
    group_velocity_ratio,
)


@dataclass
class ConfigurationResult:
    """Numerical simulation output for a single slit configuration (C1, C2, or C12)."""

    config_name: str
    params: Dict[str, float]
    t: np.ndarray
    t_max: float
    x_traj: np.ndarray
    z_traj: np.ndarray
    kx_traj: np.ndarray
    kz_traj: np.ndarray
    omega_traj: np.ndarray
    max_omega_rel_err: float
    transmitted_mask: np.ndarray
    reached_screen_mask: np.ndarray
    clicked_mask: np.ndarray
    x_hits: np.ndarray
    omega_hits: np.ndarray
    x_edges: np.ndarray
    x_centers: np.ndarray
    prob_density: np.ndarray
    vg_over_cs_initial: float
    vg_over_cs_traj: np.ndarray
    E_th: float


@dataclass
class FeynmanExperimentResult:
    """Combined results for the three Feynman double-slit configurations (C1, C2, C12)."""

    x_centers: np.ndarray
    x_edges: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    P12: np.ndarray
    P1_plus_P2: np.ndarray
    P_classical: np.ndarray
    vg_over_cs: float
    trajectories: Dict[str, ConfigurationResult]


def compute_dynamic_t_max(
    z0: float,
    z_screen: float,
    k0: float,
    params: Mapping[str, float],
    theta_max: float = 0.65,
    safety_factor: float = 1.6,
) -> float:
    """Compute dynamic integration horizon t_max from initial group velocity v_g(k0).

    Guarantees that rays launched from z = z0 with angles up to theta_max reach
    the detector screen at z = z_screen in both Lorentzian and UV superluminal regimes.
    """
    c0 = float(params.get("c0", DEFAULT_PARAMS["c0"]))
    Lambda = float(params.get("Lambda", DEFAULT_PARAMS["Lambda"]))
    v_z0 = float(params.get("v_z0", DEFAULT_PARAMS["v_z0"]))

    vg_int = c0 * float(group_velocity_ratio(k0, c0, Lambda))
    v_z_eff = max(v_z0 + vg_int * float(np.cos(theta_max)), 0.25 * c0)
    distance = abs(float(z_screen) - float(z0))
    return float(safety_factor * distance / v_z_eff)


def _build_symmetric_initial_conditions(
    n_rays: int,
    z0: float,
    k0: float,
    theta_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly mirror-symmetric initial conditions (x0, z0, kx0, kz0)."""
    thetas = np.linspace(-theta_max, theta_max, n_rays, dtype=float)
    x0 = np.zeros(n_rays, dtype=float)
    z0_arr = np.full(n_rays, float(z0), dtype=float)
    kx0 = k0 * np.sin(thetas)
    kz0 = k0 * np.cos(thetas)
    return x0, z0_arr, kx0, kz0


def _first_z_crossing(
    x_traj: np.ndarray,
    z_traj: np.ndarray,
    omega_traj: np.ndarray,
    z_target: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find first upward crossing of z = z_target for each ray via linear interpolation."""
    n_rays = z_traj.shape[0]
    crossed = np.zeros(n_rays, dtype=bool)
    x_cross = np.full(n_rays, np.nan, dtype=float)
    omega_cross = np.full(n_rays, np.nan, dtype=float)

    crossing_mask = (z_traj[:, :-1] < z_target) & (z_traj[:, 1:] >= z_target)
    has_crossing = np.any(crossing_mask, axis=1)
    first_idx = np.argmax(crossing_mask, axis=1)

    ray_indices = np.nonzero(has_crossing)[0]
    if ray_indices.size > 0:
        idx = first_idx[ray_indices]
        z_a = z_traj[ray_indices, idx]
        z_b = z_traj[ray_indices, idx + 1]
        denom = np.where(np.abs(z_b - z_a) > 1e-15, z_b - z_a, 1.0)
        frac = np.clip((z_target - z_a) / denom, 0.0, 1.0)

        x_a = x_traj[ray_indices, idx]
        x_b = x_traj[ray_indices, idx + 1]
        x_cross[ray_indices] = x_a + frac * (x_b - x_a)

        w_a = omega_traj[ray_indices, idx]
        w_b = omega_traj[ray_indices, idx + 1]
        omega_cross[ray_indices] = w_a + frac * (w_b - w_a)
        crossed[ray_indices] = True

    return crossed, x_cross, omega_cross


def run_single_configuration(
    config_name: str = "C12",
    params: Optional[Mapping[str, float]] = None,
    *,
    n_rays: int = 201,
    k0: float = 2.0,
    z0: float = -4.0,
    z_screen: float = 6.0,
    theta_max: float = 0.65,
    n_time_steps: int = 250,
    E_th: Optional[float] = None,
    wall_opacity_threshold: float = 0.5,
    x_screen_max: float = 6.0,
    n_bins: int = 61,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> ConfigurationResult:
    """Integrate N deterministic Hamiltonian rays for configuration C1, C2, or C12."""
    config_key = config_name.upper()
    if config_key not in ("C1", "C2", "C12"):
        raise ValueError(f"Unsupported configuration '{config_name}'. Use 'C1', 'C2', or 'C12'.")

    run_params = dict(DEFAULT_PARAMS)
    if params is not None:
        run_params.update({k: float(v) for k, v in params.items()})

    if config_key == "C1":
        run_params["s1"], run_params["s2"] = 1.0, 0.0
    elif config_key == "C2":
        run_params["s1"], run_params["s2"] = 0.0, 1.0
    else:
        run_params["s1"], run_params["s2"] = 1.0, 1.0

    rhs_fn = compile_hamiltonian_rhs(run_params)
    omega_fn = compile_dispersion(run_params)
    fields_fn = compile_fields(run_params)

    x0, z0_arr, kx0, kz0 = _build_symmetric_initial_conditions(
        n_rays=n_rays, z0=z0, k0=k0, theta_max=theta_max
    )
    y0 = np.concatenate([x0, z0_arr, kx0, kz0])

    t_max = compute_dynamic_t_max(
        z0=z0,
        z_screen=z_screen,
        k0=k0,
        params=run_params,
        theta_max=theta_max,
    )
    t_eval = np.linspace(0.0, t_max, n_time_steps, dtype=float)

    def ode_rhs(_t: float, y: np.ndarray) -> np.ndarray:
        x = y[0:n_rays]
        z = y[n_rays : 2 * n_rays]
        kx = y[2 * n_rays : 3 * n_rays]
        kz = y[3 * n_rays : 4 * n_rays]
        dx, dz, dkx, dkz = rhs_fn(x, z, kx, kz)
        return np.concatenate([dx, dz, dkx, dkz])

    sol = solve_ivp(
        ode_rhs,
        (0.0, t_max),
        y0,
        method="RK45",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"RK45 integration failed for {config_key}: {sol.message}")

    x_traj = sol.y[0:n_rays, :]
    z_traj = sol.y[n_rays : 2 * n_rays, :]
    kx_traj = sol.y[2 * n_rays : 3 * n_rays, :]
    kz_traj = sol.y[3 * n_rays : 4 * n_rays, :]

    # Local dispersion energy omega(t) along all trajectories
    omega_traj = omega_fn(x_traj, z_traj, kx_traj, kz_traj)
    omega_0 = omega_traj[:, 0:1]
    rel_err = np.abs(omega_traj - omega_0) / np.maximum(np.abs(omega_0), 1e-15)
    max_omega_rel_err = float(np.max(rel_err))

    # Intrinsic group velocity ratio v_g(k) / c_s along trajectories
    _, cs_traj, _, _ = fields_fn(x_traj, z_traj)
    k_mag_traj = np.hypot(kx_traj, kz_traj)
    vg_over_cs_traj = np.asarray(
        group_velocity_ratio(k_mag_traj, cs_traj, run_params["Lambda"]), dtype=float
    )
    vg_over_cs_initial = float(
        group_velocity_ratio(k0, run_params["c0"], run_params["Lambda"])
    )

    # Calibrate default PCSFT energy threshold if not provided
    if E_th is None:
        E_th_val = 0.5 * float(np.median(omega_0))
    else:
        E_th_val = float(E_th)

    # Check wall crossing at z = 0 to filter rays blocked by the opaque solid barrier
    crossed_wall, x_wall, _ = _first_z_crossing(x_traj, z_traj, omega_traj, z_target=0.0)
    transmitted_mask = np.zeros(n_rays, dtype=bool)
    if np.any(crossed_wall):
        wall_indices = np.nonzero(crossed_wall)[0]
        B_at_wall, _, _, _ = fields_fn(
            x_wall[wall_indices], np.zeros_like(x_wall[wall_indices])
        )
        transmitted_mask[wall_indices] = B_at_wall <= wall_opacity_threshold

    # Screen crossing at z = z_screen and PCSFT energy threshold detection
    reached_screen_mask, x_screen, omega_screen = _first_z_crossing(
        x_traj, z_traj, omega_traj, z_target=z_screen
    )
    clicked_mask = transmitted_mask & reached_screen_mask & (omega_screen > E_th_val)
    x_hits = x_screen[clicked_mask]
    omega_hits = omega_screen[clicked_mask]

    # Symmetric screen histogram normalized as a probability density
    x_edges = np.linspace(-x_screen_max, x_screen_max, n_bins + 1, dtype=float)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    if x_hits.size > 0:
        in_range = (x_hits >= -x_screen_max) & (x_hits <= x_screen_max)
        hits_in_range = x_hits[in_range]
        if hits_in_range.size > 0:
            prob_density, _ = np.histogram(hits_in_range, bins=x_edges, density=True)
        else:
            prob_density = np.zeros(n_bins, dtype=float)
    else:
        prob_density = np.zeros(n_bins, dtype=float)

    return ConfigurationResult(
        config_name=config_key,
        params=run_params,
        t=sol.t,
        t_max=t_max,
        x_traj=x_traj,
        z_traj=z_traj,
        kx_traj=kx_traj,
        kz_traj=kz_traj,
        omega_traj=omega_traj,
        max_omega_rel_err=max_omega_rel_err,
        transmitted_mask=transmitted_mask,
        reached_screen_mask=reached_screen_mask,
        clicked_mask=clicked_mask,
        x_hits=x_hits,
        omega_hits=omega_hits,
        x_edges=x_edges,
        x_centers=x_centers,
        prob_density=prob_density,
        vg_over_cs_initial=vg_over_cs_initial,
        vg_over_cs_traj=vg_over_cs_traj,
        E_th=E_th_val,
    )


def run_feynman_experiment(
    params: Optional[Mapping[str, float]] = None,
    *,
    n_rays: int = 201,
    k0: float = 2.0,
    z0: float = -4.0,
    z_screen: float = 6.0,
    theta_max: float = 0.65,
    n_time_steps: int = 250,
    E_th: Optional[float] = None,
    wall_opacity_threshold: float = 0.5,
    x_screen_max: float = 6.0,
    n_bins: int = 61,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> FeynmanExperimentResult:
    """Run all three Feynman double-slit configurations (C1, C2, C12) and aggregate results."""
    common_kwargs = dict(
        params=params,
        n_rays=n_rays,
        k0=k0,
        z0=z0,
        z_screen=z_screen,
        theta_max=theta_max,
        n_time_steps=n_time_steps,
        E_th=E_th,
        wall_opacity_threshold=wall_opacity_threshold,
        x_screen_max=x_screen_max,
        n_bins=n_bins,
        rtol=rtol,
        atol=atol,
    )

    res_c1 = run_single_configuration("C1", **common_kwargs)
    res_c2 = run_single_configuration("C2", **common_kwargs)
    res_c12 = run_single_configuration("C12", **common_kwargs)

    P1 = res_c1.prob_density
    P2 = res_c2.prob_density
    P12 = res_c12.prob_density
    P1_plus_P2 = P1 + P2
    P_classical = 0.5 * P1_plus_P2

    return FeynmanExperimentResult(
        x_centers=res_c12.x_centers,
        x_edges=res_c12.x_edges,
        P1=P1,
        P2=P2,
        P12=P12,
        P1_plus_P2=P1_plus_P2,
        P_classical=P_classical,
        vg_over_cs=res_c12.vg_over_cs_initial,
        trajectories={"C1": res_c1, "C2": res_c2, "C12": res_c12},
    )
