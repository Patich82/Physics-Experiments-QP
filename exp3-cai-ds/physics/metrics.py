"""
Metrics, interference diagnostics, and EXTERNAL quantum reference comparison
for exp3-cai-ds.

ONTOLOGICAL SEPARATION:
- The CA distributions P^(1)(x), P^(2)(x), P^(12)(x) come strictly from the
  deterministic integer detector counts produced by `physics.ca_engine`.
- `compute_external_quantum_reference` computes |psi_12(x, T)|^2 independently
  via scalar Huygens-Fresnel superposition ONLY for visual and metric contrast.
  It is NEVER fed back into the cellular automaton evolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.signal import find_peaks

from physics.ca_engine import LatticeConfig, SimulationRunResult, SlitConfig


@dataclass(frozen=True)
class DoubleSlitMetrics:
    """Comprehensive diagnostic metrics for a double-slit CA experiment."""

    x_coords: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    p12: np.ndarray
    p_additive: np.ndarray
    delta_12: np.ndarray
    max_abs_delta_12: float
    l2_delta_12: float
    peak_indices: np.ndarray
    peak_positions: np.ndarray
    trough_indices: np.ndarray
    visibility: float
    quantum_ref: np.ndarray
    l2_error_vs_quantum: float


def compute_external_quantum_reference(
    config: LatticeConfig,
    wavelength: float | None = None,
) -> np.ndarray:
    """
    EXTERNAL QUANTUM REFERENCE (for visual and metric comparison ONLY).

    Computes the normalized 1D screen intensity |psi_12(x, T)|^2 = |psi_1(x) + psi_2(x)|^2
    via discrete Huygens-Fresnel superposition from the two slit apertures at z_wall
    to the detector screen at z_det.
    """
    lam = config.wavelength_lat if wavelength is None else wavelength
    if lam <= 0.0:
        raise ValueError("wavelength must be strictly positive.")

    k = 2.0 * np.pi / lam
    L = float(config.z_det - config.z_wall)
    x_screen = np.arange(config.nx, dtype=np.float64)
    s1, s2 = config.slit_indices()

    def slit_amplitude(slit_xs: np.ndarray) -> np.ndarray:
        psi = np.zeros(config.nx, dtype=np.complex128)
        for xs in slit_xs:
            dx = x_screen - float(xs)
            r = np.sqrt(dx ** 2 + L ** 2)
            obliquity = L / r
            psi += obliquity * np.exp(1j * k * r) / np.sqrt(r)
        return psi

    psi_12 = slit_amplitude(s1) + slit_amplitude(s2)
    intensity = np.abs(psi_12) ** 2
    total = float(intensity.sum())
    if total <= 0.0:
        return np.zeros(config.nx, dtype=np.float64)
    return intensity / total


def compute_visibility(
    profile: np.ndarray,
    central_fraction: float = 0.6,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Compute fringe visibility V = (I_max - I_min) / (I_max + I_min) and locate
    local maxima and minima in the central illuminated region of `profile`.
    """
    n = len(profile)
    if n < 5 or float(np.max(profile)) <= 0.0:
        return 0.0, np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    margin = int(np.floor(0.5 * (1.0 - central_fraction) * n))
    lo = max(1, margin)
    hi = min(n - 1, n - margin)

    # Detect local maxima across the full screen with gentle prominence threshold
    max_val = float(np.max(profile))
    peaks, _ = find_peaks(profile, prominence=0.02 * max_val)
    if len(peaks) == 0:
        # Fallback to global maximum if profile is a single smooth lobe
        peaks = np.array([int(np.argmax(profile))], dtype=np.int64)

    troughs, _ = find_peaks(-profile, prominence=0.02 * max_val)

    # Evaluate visibility using central-region peaks and troughs when fringes exist
    central_peaks = peaks[(peaks >= lo) & (peaks <= hi)]
    central_troughs = troughs[(troughs >= lo) & (troughs <= hi)]

    if len(central_peaks) > 0 and len(central_troughs) > 0:
        i_max = float(np.max(profile[central_peaks]))
        i_min = float(np.min(profile[central_troughs]))
    else:
        window = profile[lo:hi]
        i_max = float(np.max(window))
        i_min = float(np.min(window))

    denom = i_max + i_min
    visibility = 0.0 if denom <= 0.0 else float((i_max - i_min) / denom)
    return visibility, peaks.astype(np.int64), troughs.astype(np.int64)


def l2_norm_error(p: np.ndarray, q: np.ndarray, dx: float = 1.0) -> float:
    """Discrete L2 norm ||p - q||_2 = sqrt(sum((p - q)^2) * dx)."""
    diff = np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64)
    return float(np.sqrt(np.sum(diff ** 2) * dx))


def analyze_double_slit_experiment(
    runs: Dict[SlitConfig, SimulationRunResult],
) -> DoubleSlitMetrics:
    """
    Compute P^(1), P^(2), P^(12), P_ad = P^(1) + P^(2), Delta_12(x), local maxima,
    visibility V, and L2 error against the external quantum reference |psi_12|^2.

    Normalization convention (Feynman common-flux scale):
    All three profiles P^(1), P^(2), P^(12) are normalized by the SAME flux scale
    Z = sum(N^(1) + N^(2)) (total additive transmitted counts) so that:
      - In the additive limit (Mode A), P^(12)(x) == P^(1)(x) + P^(2)(x) exactly.
      - P_ad sums to 1.0, and Delta_12(x) directly measures constructive (>0) and
        destructive (<0) redistribution relative to the additive baseline.
    """
    r1 = runs["C1"]
    r2 = runs["C2"]
    r12 = runs["C12"]
    cfg = r12.config

    c1 = r1.detector_counts.astype(np.float64)
    c2 = r2.detector_counts.astype(np.float64)
    c12 = r12.detector_counts.astype(np.float64)

    flux_scale = float(c1.sum() + c2.sum())
    if flux_scale <= 0.0:
        raise ValueError("Zero particles detected at z_det; check lattice geometry and steps T.")

    p1 = c1 / flux_scale
    p2 = c2 / flux_scale
    p12 = c12 / flux_scale
    p_additive = p1 + p2
    delta_12 = p12 - p_additive

    max_abs_delta = float(np.max(np.abs(delta_12)))
    l2_delta = l2_norm_error(p12, p_additive, dx=1.0 / cfg.nx)

    visibility, peak_idx, trough_idx = compute_visibility(p12)
    x_coords = np.arange(cfg.nx, dtype=np.float64)
    peak_positions = x_coords[peak_idx]

    # Compare normalized P^(12) density against external quantum reference
    p12_unit = p12 / float(p12.sum()) if float(p12.sum()) > 0.0 else p12
    q_ref = compute_external_quantum_reference(cfg)
    l2_vs_qm = l2_norm_error(p12_unit, q_ref, dx=1.0)

    return DoubleSlitMetrics(
        x_coords=x_coords,
        p1=p1,
        p2=p2,
        p12=p12,
        p_additive=p_additive,
        delta_12=delta_12,
        max_abs_delta_12=max_abs_delta,
        l2_delta_12=l2_delta,
        peak_indices=peak_idx,
        peak_positions=peak_positions,
        trough_indices=trough_idx,
        visibility=visibility,
        quantum_ref=q_ref,
        l2_error_vs_quantum=l2_vs_qm,
    )


def compare_resolution_convergence(
    p_coarse: np.ndarray,
    p_fine: np.ndarray,
) -> float:
    """
    Compare two screen probability densities at coarse resolution N and fine
    resolution 2*N (or k*N) in normalized continuum coordinates u in [0, 1).

    Converts discrete bin probabilities to continuous probability densities
    rho(u) = N * P_i (so integral_0^1 rho(u) du = 1), interpolates onto the
    fine grid, and returns the relative L2 norm error:
        ||rho_coarse - rho_fine||_2 / ||rho_fine||_2.
    """
    n_coarse = len(p_coarse)
    n_fine = len(p_fine)

    p_c = np.asarray(p_coarse, dtype=np.float64)
    p_f = np.asarray(p_fine, dtype=np.float64)
    if p_c.sum() <= 0.0 or p_f.sum() <= 0.0:
        raise ValueError("Probability profiles must have positive total mass.")

    rho_c = (p_c / p_c.sum()) * n_coarse
    rho_f = (p_f / p_f.sum()) * n_fine

    u_coarse = (np.arange(n_coarse, dtype=np.float64) + 0.5) / n_coarse
    u_fine = (np.arange(n_fine, dtype=np.float64) + 0.5) / n_fine

    rho_c_interp = np.interp(u_fine, u_coarse, rho_c)
    du = 1.0 / n_fine
    diff_l2 = l2_norm_error(rho_c_interp, rho_f, dx=du)
    ref_l2 = float(np.sqrt(np.sum(rho_f ** 2) * du))
    return float(diff_l2 / ref_l2) if ref_l2 > 0.0 else diff_l2
