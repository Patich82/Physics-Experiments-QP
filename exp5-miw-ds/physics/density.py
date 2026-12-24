"""Reconstrucción de densidad espacial mediante kernel gaussiano normalizado.

El kernel es una herramienta numérica de estimación de densidad (KDE),
NO una función de onda. Cada mundo conserva peso estadístico epistémico 1/N:
    rho_{N,h}^(C)(x, t) = (1 / N) * sum_{n=1}^N K_h(x - x_n^(C)(t))
    K_h(u) = [1 / (sqrt(2*pi) * h)] * exp(-u^2 / (2 * h^2))

No importa ni utiliza ninguna función de onda.
"""

from __future__ import annotations

import numpy as np


def reconstruct_density_kde(
    x_grid: np.ndarray,
    world_positions: np.ndarray,
    h: float,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Evalúa la densidad KDE gaussiana normalizada sobre x_grid."""
    if h <= 0.0:
        raise ValueError("El ancho de kernel h debe ser estrictamente positivo.")
    grid = np.asarray(x_grid, dtype=np.float64)
    worlds = np.asarray(world_positions, dtype=np.float64)
    if grid.ndim != 1:
        raise ValueError("x_grid debe ser un arreglo 1D.")
    if worlds.ndim != 1 or worlds.size < 1:
        raise ValueError("world_positions debe ser un arreglo 1D no vacío.")
    if not (np.all(np.isfinite(grid)) and np.all(np.isfinite(worlds))):
        raise ValueError("x_grid y world_positions deben contener solo valores finitos.")

    n_worlds = worlds.size
    inv_norm = 1.0 / (np.sqrt(2.0 * np.pi) * h * n_worlds)
    inv_2h2 = 0.5 / (h * h)

    rho = np.zeros_like(grid, dtype=np.float64)
    for start in range(0, grid.size, chunk_size):
        end = min(start + chunk_size, grid.size)
        diff = grid[start:end, None] - worlds[None, :]
        rho[start:end] = inv_norm * np.sum(np.exp(-(diff * diff) * inv_2h2), axis=1)
    return rho


def silverman_bandwidth(world_positions: np.ndarray) -> float:
    """Regla de Silverman como referencia heurística del ancho de kernel h."""
    worlds = np.asarray(world_positions, dtype=np.float64)
    n = worlds.size
    if n < 2:
        return 1.0
    std = float(np.std(worlds, ddof=1))
    q75, q25 = np.percentile(worlds, [75, 25])
    iqr = float(q75 - q25)
    scale = min(std, iqr / 1.34) if iqr > 0.0 else std
    if scale <= 0.0:
        scale = max(std, 1e-3)
    return float(0.9 * scale * (n ** (-0.2)))


def classical_additive_density(rho_1: np.ndarray, rho_2: np.ndarray) -> np.ndarray:
    """Referencia clásica aditiva rho_ad = 0.5 * (rho^(1) + rho^(2))."""
    return 0.5 * (np.asarray(rho_1, dtype=np.float64) + np.asarray(rho_2, dtype=np.float64))


def interference_discrepancy(
    rho_12: np.ndarray,
    rho_1: np.ndarray,
    rho_2: np.ndarray,
) -> np.ndarray:
    """Discrepancia respecto a la aditividad clásica: Delta_12 = rho^(12) - rho_ad."""
    return np.asarray(rho_12, dtype=np.float64) - classical_additive_density(rho_1, rho_2)
