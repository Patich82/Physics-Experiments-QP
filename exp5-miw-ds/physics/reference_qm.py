"""Módulo cuántico de referencia externa, estrictamente aislado del motor MIW.

ADVERTENCIA DE ARQUITECTURA:
Este módulo se utiliza exclusivamente como referencia externa de comparación
en experimentos, métricas, pruebas e interfaz. Ningún módulo de dinámica MIW
(symbolic_engine, miw_hamiltonian, miw_forces, initial_conditions, integrators,
density) puede importar este archivo.

Para paquetes gaussianos reales sin momento transversal inicial:
    psi_0(x; mu) = (2*pi*sigma^2)^(-1/4) * exp(-(x - mu)^2 / (4 * sigma^2))
    |psi_0(x; mu)|^2 = G_sigma(x - mu)

Evolución libre exacta (V = 0):
    tau = hbar * t / (2 * m * sigma^2)
    S(t) = sigma * sqrt(1 + tau^2)
    psi(x, t; mu) = (2*pi*sigma^2)^(-1/4) / sqrt(1 + i*tau) * exp(-(x - mu)^2 / (4*sigma^2*(1 + i*tau)))
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

DEFAULT_HBAR: float = 1.0
DEFAULT_MASS: float = 1.0


def gaussian_width_evolution(
    t: np.ndarray | float,
    sigma: float,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray | float:
    """Anchura espacial exacta S(t) = sigma * sqrt(1 + (hbar*t / (2*m*sigma^2))^2)."""
    if sigma <= 0.0:
        raise ValueError("sigma debe ser estrictamente positiva.")
    if m <= 0.0:
        raise ValueError("m debe ser estrictamente positiva.")
    tau = (hbar * np.asarray(t, dtype=np.float64)) / (2.0 * m * sigma * sigma)
    res = sigma * np.sqrt(1.0 + tau * tau)
    return float(res) if np.ndim(t) == 0 else res


def single_gaussian_wavefunction(
    x: np.ndarray,
    t: float,
    mu: float,
    sigma: float,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray:
    """Solución analítica libre de un paquete gaussiano real centrado en mu."""
    if sigma <= 0.0 or m <= 0.0:
        raise ValueError("sigma y m deben ser estrictamente positivos.")
    x_arr = np.asarray(x, dtype=np.float64)
    tau = (hbar * t) / (2.0 * m * sigma * sigma)
    denom = 1.0 + 1j * tau
    pref = (2.0 * np.pi * sigma * sigma) ** (-0.25) / np.sqrt(denom)
    return pref * np.exp(-((x_arr - mu) ** 2) / (4.0 * sigma * sigma * denom))


def single_gaussian_density(
    x: np.ndarray,
    t: float,
    mu: float,
    sigma: float,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray:
    """Densidad analítica libre |psi(x, t; mu)|^2 = G_{S(t)}(x - mu)."""
    x_arr = np.asarray(x, dtype=np.float64)
    s_t = float(gaussian_width_evolution(t, sigma=sigma, hbar=hbar, m=m))
    return np.exp(-((x_arr - mu) ** 2) / (2.0 * s_t * s_t)) / (np.sqrt(2.0 * np.pi) * s_t)


def double_slit_overlap(d: float, sigma: float) -> float:
    """Solapamiento <psi_0(-d/2) | psi_0(+d/2)> = exp(-d^2 / (8*sigma^2))."""
    if sigma <= 0.0:
        raise ValueError("sigma debe ser estrictamente positiva.")
    return float(np.exp(-(d * d) / (8.0 * sigma * sigma)))


def double_slit_wavefunction(
    x: np.ndarray,
    t: float,
    d: float,
    sigma: float,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray:
    """Superposición coherente normalizada de dos paquetes gaussianos en x = +-d/2."""
    psi_1 = single_gaussian_wavefunction(x, t=t, mu=-0.5 * d, sigma=sigma, hbar=hbar, m=m)
    psi_2 = single_gaussian_wavefunction(x, t=t, mu=+0.5 * d, sigma=sigma, hbar=hbar, m=m)
    overlap = double_slit_overlap(d=d, sigma=sigma)
    norm = 1.0 / np.sqrt(2.0 * (1.0 + overlap))
    return norm * (psi_1 + psi_2)


def double_slit_density(
    x: np.ndarray,
    t: float,
    d: float,
    sigma: float,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> np.ndarray:
    """Densidad cuántica de referencia |psi_12(x, t)|^2 con término cruzado exacto."""
    psi_12 = double_slit_wavefunction(x, t=t, d=d, sigma=sigma, hbar=hbar, m=m)
    return np.abs(psi_12) ** 2


def split_step_fft(
    psi0: np.ndarray,
    x_grid: np.ndarray,
    t_final: float,
    n_steps: int = 200,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    v_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> np.ndarray:
    """Solver independiente Split-Step Fourier (Strang splitting) en malla uniforme.

    Utilizado para verificar la solución analítica y comprobar convergencia de malla.
    """
    if n_steps < 1:
        raise ValueError("n_steps debe ser >= 1.")
    if t_final < 0.0:
        raise ValueError("t_final debe ser >= 0.")
    x_arr = np.asarray(x_grid, dtype=np.float64)
    psi = np.asarray(psi0, dtype=np.complex128).copy()
    if x_arr.ndim != 1 or psi.shape != x_arr.shape:
        raise ValueError("psi0 y x_grid deben ser arreglos 1D de igual longitud.")
    if t_final == 0.0:
        return psi

    dx = float(x_arr[1] - x_arr[0])
    if not np.allclose(np.diff(x_arr), dx, rtol=1e-6, atol=1e-12):
        raise ValueError("x_grid debe ser uniforme para split_step_fft.")

    k = 2.0 * np.pi * np.fft.fftfreq(x_arr.size, d=dx)
    dt = t_final / float(n_steps)
    kinetic_phase = np.exp(-1j * (hbar * (k ** 2) / (2.0 * m)) * dt)

    if v_ext is None:
        # En evolución libre V=0 el propagador en espacio de momentos es exacto
        psi_k = np.fft.fft(psi)
        psi_k *= np.exp(-1j * (hbar * (k ** 2) / (2.0 * m)) * t_final)
        return np.fft.ifft(psi_k)

    v_vals = np.asarray(v_ext(x_arr), dtype=np.float64)
    half_potential_phase = np.exp(-0.5j * (v_vals / hbar) * dt)

    for _ in range(n_steps):
        psi *= half_potential_phase
        psi = np.fft.ifft(np.fft.fft(psi) * kinetic_phase)
        psi *= half_potential_phase
    return psi
