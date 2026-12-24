"""Vectorized deterministic Hamiltonian ray solver v2 for the MERIDU 2D simulator.

Upgrades in v2:
- Dimensionally consistent Bogoliubov dispersion parameterized by alpha_B = hbar/(2 m*).
- Explicit separation of laboratory-frame group velocity |v_g| / c_s and comoving
  fluid-frame group velocity |v_g - v_s| / c_s.
- Adaptive Gaussian KDE (Scott/Silverman) or user-configurable bandwidth alongside
  raw impact histograms on a shared common-flux scale, eliminating finite-ray
  discretization artifacts while preserving exact additivity in the trivial limit.
- Built-in N -> 2N convergence audit returning L2 norm differences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp

from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    coherence_length,
    comoving_group_velocity_ratio,
    compile_dispersion,
    compile_fields,
    compile_hamiltonian_rhs,
)

BandwidthSpec = Union[str, float]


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
    raw_hist_density: np.ndarray
    kde_bandwidth_used: float
    vg_comoving_over_cs_initial: float
    vg_lab_over_cs_initial: float
    vg_comoving_over_cs_traj: np.ndarray
    vg_lab_over_cs_traj: np.ndarray
    xi_k0: float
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
    delta_12: np.ndarray
    raw_H1: np.ndarray
    raw_H2: np.ndarray
    raw_H12: np.ndarray
    kde_bandwidth_used: float
    vg_comoving_over_cs: float
    vg_lab_over_cs: float
    xi_k0: float
    trajectories: Dict[str, ConfigurationResult]


@dataclass
class ConvergenceResult:
    """N vs 2N ray-count convergence diagnostic for discarding KDE discretization artifacts."""

    n_coarse: int
    n_fine: int
    x_centers: np.ndarray
    P12_coarse: np.ndarray
    P12_fine: np.ndarray
    l2_error: float
    relative_l2_error: float
    max_abs_diff: float
    bandwidth_used: float


def compute_dynamic_t_max(
    z0: float,
    z_screen: float,
    k0: float,
    params: Mapping[str, float],
    theta_max: float = 0.65,
    safety_factor: float = 1.6,
) -> float:
    """Compute dynamic integration horizon t_max from initial comoving group velocity."""
    c0 = float(params.get("c0", DEFAULT_PARAMS["c0"]))
    alpha_B = float(params.get("alpha_B", DEFAULT_PARAMS["alpha_B"]))
    v_z0 = float(params.get("v_z0", DEFAULT_PARAMS["v_z0"]))

    vg_comoving = c0 * float(comoving_group_velocity_ratio(k0, c0, alpha_B))
    v_z_eff = max(v_z0 + vg_comoving * float(np.cos(theta_max)), 0.25 * c0)
    distance = abs(float(z_screen) - float(z0))
    return float(safety_factor * distance / v_z_eff)


def compute_adaptive_bandwidth(
    samples: np.ndarray,
    method: BandwidthSpec = "scott",
    min_bandwidth: float = 0.08,
) -> float:
    """Compute Gaussian KDE bandwidth via Scott or Silverman rule, or return explicit float."""
    if isinstance(method, (int, float)):
        bw = float(method)
        if bw <= 0.0:
            raise ValueError("Numeric KDE bandwidth must be strictly positive.")
        return bw

    rule = str(method).strip().lower()
    if rule not in ("scott", "silverman"):
        raise ValueError(f"Unsupported KDE bandwidth rule '{method}'. Use 'scott', 'silverman', or float.")

    arr = np.asarray(samples, dtype=float)
    n = arr.size
    if n < 2:
        return max(min_bandwidth, 0.25)

    std = float(np.std(arr, ddof=1))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    robust_scale = min(std, iqr / 1.34) if iqr > 0.0 else std
    if robust_scale <= 1e-12:
        return max(min_bandwidth, 0.25)

    if rule == "scott":
        h = std * (n ** (-1.0 / 5.0))
    else:
        h = 0.9 * robust_scale * (n ** (-1.0 / 5.0))

    return float(max(h, min_bandwidth))


def evaluate_gaussian_kde(
    x_grid: np.ndarray,
    samples: np.ndarray,
    bandwidth: float,
    flux_norm: Optional[float] = None,
) -> np.ndarray:
    """Evaluate Gaussian KDE on x_grid normalized by `flux_norm` (defaults to len(samples)).

    Using a shared `bandwidth` and shared `flux_norm` across C1, C2, and C12 guarantees
    exact linearity: if hits(C12) = hits(C1) U hits(C2) (disjoint), then
        P12(x) == P1(x) + P2(x)
    to machine precision.
    """
    pts = np.asarray(samples, dtype=float)
    if pts.size == 0:
        return np.zeros_like(x_grid, dtype=float)

    denom_n = float(pts.size) if flux_norm is None else float(flux_norm)
    if denom_n <= 0.0:
        return np.zeros_like(x_grid, dtype=float)

    diff = (x_grid[:, np.newaxis] - pts[np.newaxis, :]) / bandwidth
    kernel_sum = np.sum(np.exp(-0.5 * diff**2), axis=1)
    return kernel_sum / (denom_n * bandwidth * np.sqrt(2.0 * np.pi))


def evaluate_raw_histogram(
    x_edges: np.ndarray,
    samples: np.ndarray,
    flux_norm: Optional[float] = None,
) -> np.ndarray:
    """Evaluate raw impact histogram on x_edges normalized by `flux_norm * dx`."""
    n_bins = len(x_edges) - 1
    pts = np.asarray(samples, dtype=float)
    if pts.size == 0:
        return np.zeros(n_bins, dtype=float)

    denom_n = float(pts.size) if flux_norm is None else float(flux_norm)
    if denom_n <= 0.0:
        return np.zeros(n_bins, dtype=float)

    counts, _ = np.histogram(pts, bins=x_edges)
    widths = np.diff(x_edges)
    return counts.astype(float) / (denom_n * widths)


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
    n_bins: int = 121,
    kde_bandwidth: BandwidthSpec = "scott",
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

    # Separate laboratory-frame v_g and comoving fluid-frame v_g' = v_g - v_s
    vgx_traj, vgz_traj, _, _ = rhs_fn(x_traj, z_traj, kx_traj, kz_traj)
    _, cs_traj, vsx_traj, vsz_traj = fields_fn(x_traj, z_traj)

    vg_lab_over_cs_traj = np.hypot(vgx_traj, vgz_traj) / cs_traj
    vg_comoving_over_cs_traj = np.hypot(vgx_traj - vsx_traj, vgz_traj - vsz_traj) / cs_traj

    # Initial axial (theta = 0) group velocity diagnostics at source (x=0, z=z0)
    vgx0, vgz0, _, _ = rhs_fn(0.0, float(z0), 0.0, float(k0))
    _, cs0, vsx0, vsz0 = fields_fn(0.0, float(z0))
    vg_lab_over_cs_initial = float(np.hypot(vgx0, vgz0) / cs0)
    vg_comoving_over_cs_initial = float(np.hypot(vgx0 - vsx0, vgz0 - vsz0) / cs0)
    xi_k0 = float(coherence_length(run_params["alpha_B"], float(cs0)) * k0)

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

    # Symmetric screen grid for KDE & raw histogram
    x_edges = np.linspace(-x_screen_max, x_screen_max, n_bins + 1, dtype=float)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    in_range = (x_hits >= -x_screen_max) & (x_hits <= x_screen_max)
    hits_in_range = x_hits[in_range]

    bw_used = compute_adaptive_bandwidth(hits_in_range, method=kde_bandwidth)
    prob_density = evaluate_gaussian_kde(x_centers, hits_in_range, bandwidth=bw_used)
    raw_hist_density = evaluate_raw_histogram(x_edges, hits_in_range)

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
        raw_hist_density=raw_hist_density,
        kde_bandwidth_used=bw_used,
        vg_comoving_over_cs_initial=vg_comoving_over_cs_initial,
        vg_lab_over_cs_initial=vg_lab_over_cs_initial,
        vg_comoving_over_cs_traj=vg_comoving_over_cs_traj,
        vg_lab_over_cs_traj=vg_lab_over_cs_traj,
        xi_k0=xi_k0,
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
    n_bins: int = 121,
    kde_bandwidth: BandwidthSpec = "scott",
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> FeynmanExperimentResult:
    """Run C1, C2, and C12 and reconstruct P1, P2, P12 on a shared common-flux KDE scale.

    Using the same bandwidth `h` (derived via Scott/Silverman from C12 hits or given as float)
    and common flux scale `Z = N_1 + N_2` guarantees that:
      - integral (P1 + P2) dx == 1.0
      - In the trivial uniform limit (c_s = const, v_s = 0), P12(x) == P1(x) + P2(x) exactly.
    """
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
        kde_bandwidth=kde_bandwidth,
        rtol=rtol,
        atol=atol,
    )

    res_c1 = run_single_configuration("C1", **common_kwargs)
    res_c2 = run_single_configuration("C2", **common_kwargs)
    res_c12 = run_single_configuration("C12", **common_kwargs)

    x_edges = res_c12.x_edges
    x_centers = res_c12.x_centers

    def _in_range(hits: np.ndarray) -> np.ndarray:
        return hits[(hits >= -x_screen_max) & (hits <= x_screen_max)]

    h1 = _in_range(res_c1.x_hits)
    h2 = _in_range(res_c2.x_hits)
    h12 = _in_range(res_c12.x_hits)

    # Shared bandwidth across C1, C2, C12
    pooled = h12 if h12.size >= 2 else np.concatenate([h1, h2])
    shared_bw = compute_adaptive_bandwidth(pooled, method=kde_bandwidth)

    # Shared common-flux normalization Z = N_1 + N_2 (fallback to N_12 if needed)
    flux_norm = float(h1.size + h2.size)
    if flux_norm <= 0.0:
        flux_norm = float(h12.size) if h12.size > 0 else 1.0

    P1 = evaluate_gaussian_kde(x_centers, h1, bandwidth=shared_bw, flux_norm=flux_norm)
    P2 = evaluate_gaussian_kde(x_centers, h2, bandwidth=shared_bw, flux_norm=flux_norm)
    P12 = evaluate_gaussian_kde(x_centers, h12, bandwidth=shared_bw, flux_norm=flux_norm)
    P1_plus_P2 = P1 + P2
    delta_12 = P12 - P1_plus_P2

    raw_H1 = evaluate_raw_histogram(x_edges, h1, flux_norm=flux_norm)
    raw_H2 = evaluate_raw_histogram(x_edges, h2, flux_norm=flux_norm)
    raw_H12 = evaluate_raw_histogram(x_edges, h12, flux_norm=flux_norm)

    return FeynmanExperimentResult(
        x_centers=x_centers,
        x_edges=x_edges,
        P1=P1,
        P2=P2,
        P12=P12,
        P1_plus_P2=P1_plus_P2,
        delta_12=delta_12,
        raw_H1=raw_H1,
        raw_H2=raw_H2,
        raw_H12=raw_H12,
        kde_bandwidth_used=shared_bw,
        vg_comoving_over_cs=res_c12.vg_comoving_over_cs_initial,
        vg_lab_over_cs=res_c12.vg_lab_over_cs_initial,
        xi_k0=res_c12.xi_k0,
        trajectories={"C1": res_c1, "C2": res_c2, "C12": res_c12},
    )


def run_n_convergence_study(
    params: Optional[Mapping[str, float]] = None,
    *,
    n_rays: int = 201,
    k0: float = 2.0,
    z0: float = -4.0,
    z_screen: float = 6.0,
    theta_max: float = 0.65,
    n_time_steps: int = 250,
    E_th: Optional[float] = None,
    x_screen_max: float = 6.0,
    n_bins: int = 121,
    kde_bandwidth: BandwidthSpec = "scott",
) -> ConvergenceResult:
    """Compare C12 screen density between N rays and 2N rays in L2 norm."""
    n_fine = 2 * n_rays - 1  # preserves symmetric ray spacing about theta = 0

    res_coarse = run_single_configuration(
        "C12",
        params=params,
        n_rays=n_rays,
        k0=k0,
        z0=z0,
        z_screen=z_screen,
        theta_max=theta_max,
        n_time_steps=n_time_steps,
        E_th=E_th,
        x_screen_max=x_screen_max,
        n_bins=n_bins,
        kde_bandwidth=kde_bandwidth,
    )
    res_fine = run_single_configuration(
        "C12",
        params=params,
        n_rays=n_fine,
        k0=k0,
        z0=z0,
        z_screen=z_screen,
        theta_max=theta_max,
        n_time_steps=n_time_steps,
        E_th=E_th,
        x_screen_max=x_screen_max,
        n_bins=n_bins,
        kde_bandwidth=kde_bandwidth,
    )

    x_centers = res_fine.x_centers
    dx = float(x_centers[1] - x_centers[0])

    # Evaluate both on the fine run's bandwidth so L2 measures ray-sampling convergence cleanly
    bw = res_fine.kde_bandwidth_used
    h_c = res_coarse.x_hits[(res_coarse.x_hits >= -x_screen_max) & (res_coarse.x_hits <= x_screen_max)]
    h_f = res_fine.x_hits[(res_fine.x_hits >= -x_screen_max) & (res_fine.x_hits <= x_screen_max)]

    p_c = evaluate_gaussian_kde(x_centers, h_c, bandwidth=bw)
    p_f = evaluate_gaussian_kde(x_centers, h_f, bandwidth=bw)

    diff = p_c - p_f
    l2_err = float(np.sqrt(np.sum(diff**2) * dx))
    ref_l2 = float(np.sqrt(np.sum(p_f**2) * dx))
    rel_l2 = float(l2_err / ref_l2) if ref_l2 > 0.0 else l2_err

    return ConvergenceResult(
        n_coarse=n_rays,
        n_fine=n_fine,
        x_centers=x_centers,
        P12_coarse=p_c,
        P12_fine=p_f,
        l2_error=l2_err,
        relative_l2_error=rel_l2,
        max_abs_diff=float(np.max(np.abs(diff))),
        bandwidth_used=bw,
    )
