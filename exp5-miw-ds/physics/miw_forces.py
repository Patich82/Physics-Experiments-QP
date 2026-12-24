"""Cálculo vectorizado O(N) del gradiente de U_N y de las fuerzas MIW.

Derivación exacta:
    r_n = 1 / (x_{n+1} - x_n) para n = 1, ..., N-1; r_0 = r_N = 0.
    w_n = r_n - r_{n-1} para n = 1, ..., N.
    U_N = (hbar^2 / (8 m)) * sum_{n=1}^N w_n^2.

Por regla de la cadena:
    dU_N / dr_k = (hbar^2 / (4 m)) * (w_k - w_{k+1}),   k = 1, ..., N-1.
    dr_k / dx_k = +r_k^2,   dr_k / dx_{k+1} = -r_k^2.
    g_k = (dU_N / dr_k) * r_k^2,   con g_0 = g_N = 0.
    dU_N / dx_n = g_n - g_{n-1}.
    F_{n,int} = -dU_N / dx_n = g_{n-1} - g_n.

Nótese que sum_n F_{n,int} = g_0 - g_N = 0 exactamente por suma telescópica.
No importa ni utiliza ninguna función de onda.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from physics.miw_hamiltonian import (
    DEFAULT_HBAR,
    DEFAULT_MASS,
    NumericalInstabilityError,
    interworld_potential,
    reciprocal_separations,
    validate_world_positions,
)


def interworld_gradient(
    x: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray:
    """Calcula el gradiente vectorizado dU_N / dx en O(N)."""
    if m <= 0.0:
        raise ValueError("La masa m debe ser estrictamente positiva.")
    if hbar < 0.0:
        raise ValueError("hbar debe ser no negativo.")
    x_arr = validate_world_positions(x)
    n_worlds = x_arr.size
    if hbar == 0.0 or n_worlds <= 1:
        return np.zeros(n_worlds, dtype=np.float64)

    r = reciprocal_separations(x_arr)  # longitud N+1: r[0]=0, r[N]=0
    w = r[1:] - r[:-1]                 # longitud N: w[0..N-1] = r_1-r_0 .. r_N-r_{N-1}

    # g tiene longitud N+1 con g[0] = g[N] = 0
    g = np.zeros(n_worlds + 1, dtype=np.float64)
    r_inner = r[1:n_worlds]            # longitud N-1
    prefactor = (hbar ** 2) / (4.0 * m)
    g[1:n_worlds] = prefactor * (w[:-1] - w[1:]) * (r_inner ** 2)

    grad = g[1:] - g[:-1]
    if not np.all(np.isfinite(grad)):
        raise NumericalInstabilityError("Se detectaron valores no finitos en el gradiente de U_N.")
    return grad


def interworld_forces(
    x: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray:
    """Devuelve las fuerzas internas F_int = -dU_N/dx."""
    return -interworld_gradient(x, hbar=hbar, m=m)


def interworld_potential_and_forces(
    x: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> tuple[float, np.ndarray, float]:
    """Calcula en una sola pasada (U_N, F_int, min_sep) validando orden y finitud."""
    if m <= 0.0:
        raise ValueError("La masa m debe ser estrictamente positiva.")
    if hbar < 0.0:
        raise ValueError("hbar debe ser no negativo.")
    x_arr = validate_world_positions(x)
    n_worlds = x_arr.size
    if n_worlds <= 1:
        return 0.0, np.zeros(n_worlds, dtype=np.float64), float("inf")
    diffs = np.diff(x_arr)
    min_sep = float(np.min(diffs))
    if hbar == 0.0:
        return 0.0, np.zeros(n_worlds, dtype=np.float64), min_sep

    r = np.zeros(n_worlds + 1, dtype=np.float64)
    r_inner = 1.0 / diffs
    r[1:n_worlds] = r_inner
    w = r[1:] - r[:-1]
    u_val = (hbar ** 2 / (8.0 * m)) * float(np.dot(w, w))

    g = np.zeros(n_worlds + 1, dtype=np.float64)
    g[1:n_worlds] = ((hbar ** 2) / (4.0 * m)) * (w[:-1] - w[1:]) * (r_inner * r_inner)
    f_int = g[:-1] - g[1:]
    if not (np.isfinite(u_val) and np.all(np.isfinite(f_int))):
        raise NumericalInstabilityError("Valores no finitos en U_N o F_int.")
    return u_val, f_int, min_sep


def zero_force(x: np.ndarray) -> np.ndarray:
    """Fuerza externa nula -V'(x) = 0."""
    return np.zeros_like(np.asarray(x, dtype=np.float64))


def harmonic_force(x: np.ndarray, m: float = DEFAULT_MASS, omega: float = 1.0) -> np.ndarray:
    """Fuerza externa armónica -V'(x) = -m * omega^2 * x."""
    x_arr = np.asarray(x, dtype=np.float64)
    return -m * (omega ** 2) * x_arr


def total_forces(
    x: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    f_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Calcula la fuerza total dp/dt = F_ext(x) - dU_N/dx."""
    x_arr = validate_world_positions(x)
    f_int = interworld_forces(x_arr, hbar=hbar, m=m)
    if f_ext is None:
        return f_int
    f_e = np.asarray(f_ext(x_arr), dtype=np.float64)
    if f_e.shape != x_arr.shape or not np.all(np.isfinite(f_e)):
        raise NumericalInstabilityError("Fuerza externa con forma inválida o valores no finitos.")
    return f_e + f_int


def finite_difference_gradient(
    x: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    eps: float = 1e-6,
) -> np.ndarray:
    """Aproxima dU_N/dx mediante diferencias finitas centradas para verificación."""
    x_arr = validate_world_positions(x)
    n_worlds = x_arr.size
    grad_fd = np.zeros(n_worlds, dtype=np.float64)
    for idx in range(n_worlds):
        x_plus = x_arr.copy()
        x_minus = x_arr.copy()
        x_plus[idx] += eps
        x_minus[idx] -= eps
        u_plus = interworld_potential(x_plus, hbar=hbar, m=m)
        u_minus = interworld_potential(x_minus, hbar=hbar, m=m)
        grad_fd[idx] = (u_plus - u_minus) / (2.0 * eps)
    return grad_fd
