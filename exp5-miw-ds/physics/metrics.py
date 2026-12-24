"""Métricas cuantitativas para verificación y comparación de MIW-DS.

Este módulo puede comparar densidades MIW contra referencias externas
(por ejemplo physics.reference_qm), manteniendo el motor MIW completamente aislado.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import find_peaks

from physics.density import classical_additive_density


def l1_distance(x_grid: np.ndarray, rho_a: np.ndarray, rho_b: np.ndarray) -> float:
    """Calcula la distancia L1: integral |rho_a(x) - rho_b(x)| dx."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    diff = np.abs(np.asarray(rho_a, dtype=np.float64) - np.asarray(rho_b, dtype=np.float64))
    return float(trapezoid(diff, x_arr))


def l2_distance(x_grid: np.ndarray, rho_a: np.ndarray, rho_b: np.ndarray) -> float:
    """Calcula la distancia L2: sqrt(integral (rho_a(x) - rho_b(x))^2 dx)."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    diff = np.asarray(rho_a, dtype=np.float64) - np.asarray(rho_b, dtype=np.float64)
    return float(np.sqrt(trapezoid(diff * diff, x_arr)))


def additivity_error(
    x_grid: np.ndarray,
    rho_12: np.ndarray,
    rho_1: np.ndarray,
    rho_2: np.ndarray,
) -> float:
    """Calcula A(N) = integral |rho^(12)_N - 0.5*(rho^(1)_N + rho^(2)_N)| dx."""
    rho_ad = classical_additive_density(rho_1, rho_2)
    return l1_distance(x_grid, rho_12, rho_ad)


def two_world_analytical_separation(
    t: np.ndarray | float,
    q0: float,
    hbar: float = 1.0,
    m: float = 1.0,
) -> np.ndarray | float:
    """Solución analítica libre para dos mundos: q(t) = sqrt(q0^2 + (hbar*t / (m*q0))^2)."""
    if q0 <= 0.0:
        raise ValueError("q0 debe ser estrictamente positivo.")
    if m <= 0.0:
        raise ValueError("m debe ser estrictamente positiva.")
    t_arr = np.asarray(t, dtype=np.float64)
    res = np.sqrt(q0 * q0 + (hbar * t_arr / (m * q0)) ** 2)
    return float(res) if np.ndim(t) == 0 else res


def harmonic_ground_energy_per_world_toy(
    n_worlds: int,
    hbar: float = 1.0,
    omega: float = 1.0,
) -> float:
    """Energía media por mundo del modelo MIW de juguete: E_N = (1 - 1/N) * hbar * omega / 2."""
    if n_worlds < 1:
        raise ValueError("n_worlds debe ser >= 1.")
    return float((1.0 - 1.0 / float(n_worlds)) * 0.5 * hbar * omega)


def find_fringe_metrics(
    x_grid: np.ndarray,
    rho: np.ndarray,
    region: Optional[Tuple[float, float]] = None,
    prominence_fraction: float = 0.02,
    min_peak_distance_x: Optional[float] = None,
) -> Dict[str, Any]:
    """Detecta máximos, mínimos, separación media entre franjas y visibilidad V.

    La visibilidad V = (I_max - I_min) / (I_max + I_min) se calcula en la región declarada
    usando el máximo más cercano al centro (x=0) y el promedio de los dos mínimos adyacentes
    (o el mínimo más cercano dentro de la región si solo existe uno).
    """
    x_arr = np.asarray(x_grid, dtype=np.float64)
    y_arr = np.asarray(rho, dtype=np.float64)

    if region is None:
        region_bounds = (float(x_arr[0]), float(x_arr[-1]))
        mask = np.ones_like(x_arr, dtype=bool)
    else:
        region_bounds = (float(region[0]), float(region[1]))
        mask = (x_arr >= region_bounds[0]) & (x_arr <= region_bounds[1])

    x_reg = x_arr[mask]
    y_reg = y_arr[mask]

    if x_reg.size < 5:
        return {
            "region": region_bounds,
            "maxima_x": [],
            "maxima_y": [],
            "minima_x": [],
            "minima_y": [],
            "fringe_spacings": [],
            "mean_fringe_spacing": float("nan"),
            "std_fringe_spacing": float("nan"),
            "visibility": float("nan"),
            "visibility_i_max": float("nan"),
            "visibility_i_min": float("nan"),
            "n_maxima": 0,
            "n_minima": 0,
        }

    dx = float(np.median(np.diff(x_reg)))
    y_peak_global = float(np.max(y_reg))
    prominence = max(prominence_fraction * y_peak_global, 1e-12)
    dist_pts = max(1, int(round(min_peak_distance_x / dx))) if min_peak_distance_x else 1

    max_idx, _ = find_peaks(y_reg, prominence=prominence, distance=dist_pts)
    min_idx, _ = find_peaks(-y_reg, prominence=prominence, distance=dist_pts)

    max_x = x_reg[max_idx]
    max_y = y_reg[max_idx]
    min_x = x_reg[min_idx]
    min_y = y_reg[min_idx]

    if max_x.size >= 2:
        spacings = np.diff(max_x)
        mean_spacing = float(np.mean(spacings))
        std_spacing = float(np.std(spacings, ddof=1)) if spacings.size > 1 else 0.0
    else:
        spacings = np.array([], dtype=np.float64)
        mean_spacing = float("nan")
        std_spacing = float("nan")

    # Visibilidad en el centro de la región declarada
    visibility = float("nan")
    i_max_val = float("nan")
    i_min_val = float("nan")
    if max_x.size >= 1 and min_x.size >= 1:
        center_max_idx = int(np.argmin(np.abs(max_x)))
        x_c = float(max_x[center_max_idx])
        i_max_val = float(max_y[center_max_idx])

        # Buscar mínimos inmediatamente a izquierda y derecha del máximo central
        left_mins = min_y[min_x < x_c]
        right_mins = min_y[min_x > x_c]
        adj_mins: List[float] = []
        if left_mins.size > 0:
            adj_mins.append(float(left_mins[-1]))
        if right_mins.size > 0:
            adj_mins.append(float(right_mins[0]))
        if adj_mins:
            i_min_val = float(np.mean(adj_mins))
        else:
            nearest_min_idx = int(np.argmin(np.abs(min_x - x_c)))
            i_min_val = float(min_y[nearest_min_idx])

        denom = i_max_val + i_min_val
        if denom > 0.0:
            visibility = float((i_max_val - i_min_val) / denom)

    return {
        "region": region_bounds,
        "maxima_x": [float(v) for v in max_x],
        "maxima_y": [float(v) for v in max_y],
        "minima_x": [float(v) for v in min_x],
        "minima_y": [float(v) for v in min_y],
        "fringe_spacings": [float(v) for v in spacings],
        "mean_fringe_spacing": mean_spacing,
        "std_fringe_spacing": std_spacing,
        "visibility": visibility,
        "visibility_i_max": i_max_val,
        "visibility_i_min": i_min_val,
        "n_maxima": int(max_x.size),
        "n_minima": int(min_x.size),
    }


def evaluate_double_slit_metrics(
    x_grid: np.ndarray,
    rho_12: np.ndarray,
    rho_1: np.ndarray,
    rho_2: np.ndarray,
    rho_ref: np.ndarray,
    fringe_region: Optional[Tuple[float, float]] = None,
    prominence_fraction: float = 0.02,
    min_peak_distance_x: Optional[float] = None,
) -> Dict[str, Any]:
    """Calcula el conjunto mínimo de métricas cuantitativas de la doble rendija."""
    e1 = l1_distance(x_grid, rho_12, rho_ref)
    e2 = l2_distance(x_grid, rho_12, rho_ref)
    a_err = additivity_error(x_grid, rho_12, rho_1, rho_2)

    fringes_miw = find_fringe_metrics(
        x_grid,
        rho_12,
        region=fringe_region,
        prominence_fraction=prominence_fraction,
        min_peak_distance_x=min_peak_distance_x,
    )
    fringes_ref = find_fringe_metrics(
        x_grid,
        rho_ref,
        region=fringe_region,
        prominence_fraction=prominence_fraction,
        min_peak_distance_x=min_peak_distance_x,
    )

    return {
        "E1": e1,
        "E2": e2,
        "A": a_err,
        "miw_fringes": fringes_miw,
        "ref_fringes": fringes_ref,
    }
