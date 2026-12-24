"""Inicialización determinista por cuantiles para el modelo MIW-DS.

No utiliza muestreo aleatorio ni funciones de onda.
Las distribuciones iniciales se definen únicamente mediante densidades espaciales:
    G_sigma(x) = [1 / (sqrt(2*pi) * sigma)] * exp(-x^2 / (2 * sigma^2))
    P0^(1)(x)  = G_sigma(x + d/2)
    P0^(2)(x)  = G_sigma(x - d/2)
    P0^(12)(x) = 0.5 * [G_sigma(x + d/2) + G_sigma(x - d/2)]

Los mundos se inicializan en los cuantiles deterministas:
    x_n^(C)(0) = F_C^{-1}((n - 0.5) / N),  n = 1, ..., N
    p_n^(C)(0) = 0.
"""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np
from scipy import integrate, optimize
from scipy.special import ndtr, ndtri

from physics.miw_hamiltonian import minimum_separation, validate_world_positions

ConfigType = Union[str, int]


def normalize_config(config: ConfigType) -> str:
    """Normaliza la etiqueta de configuración C a '1', '2' o '12'."""
    cfg = str(config).strip()
    if cfg not in {"1", "2", "12"}:
        raise ValueError(f"Configuración inválida '{config}'. Debe ser '1', '2' o '12'.")
    return cfg


def gaussian_pdf(x: np.ndarray | float, mu: float = 0.0, sigma: float = 1.0) -> np.ndarray:
    """Densidad gaussiana normalizada G_sigma(x - mu)."""
    if sigma <= 0.0:
        raise ValueError("sigma debe ser estrictamente positiva.")
    x_arr = np.asarray(x, dtype=np.float64)
    z = (x_arr - mu) / sigma
    return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * sigma)


def slit_pdf(x: np.ndarray | float, config: ConfigType, d: float, sigma: float) -> np.ndarray:
    """Densidad espacial inicial P0^(C)(x) para C in {'1', '2', '12'}."""
    cfg = normalize_config(config)
    if d < 0.0:
        raise ValueError("La separación entre rendijas d debe ser >= 0.")
    if sigma <= 0.0:
        raise ValueError("sigma debe ser estrictamente positiva.")
    if cfg == "1":
        return gaussian_pdf(x, mu=-0.5 * d, sigma=sigma)
    if cfg == "2":
        return gaussian_pdf(x, mu=+0.5 * d, sigma=sigma)
    return 0.5 * (
        gaussian_pdf(x, mu=-0.5 * d, sigma=sigma)
        + gaussian_pdf(x, mu=+0.5 * d, sigma=sigma)
    )


def slit_cdf(x: np.ndarray | float, config: ConfigType, d: float, sigma: float) -> np.ndarray:
    """Función de distribución acumulada F_C(x) para C in {'1', '2', '12'}."""
    cfg = normalize_config(config)
    if d < 0.0:
        raise ValueError("La separación entre rendijas d debe ser >= 0.")
    if sigma <= 0.0:
        raise ValueError("sigma debe ser estrictamente positiva.")
    x_arr = np.asarray(x, dtype=np.float64)
    if cfg == "1":
        return ndtr((x_arr + 0.5 * d) / sigma)
    if cfg == "2":
        return ndtr((x_arr - 0.5 * d) / sigma)
    return 0.5 * (ndtr((x_arr + 0.5 * d) / sigma) + ndtr((x_arr - 0.5 * d) / sigma))


def _mixture_quantile_brentq(u: float, d: float, sigma: float) -> float:
    """Invierte F_12(x) = u mediante scipy.optimize.brentq con bracket garantizado."""
    if not (0.0 < u < 1.0):
        raise ValueError(f"El cuantil u debe estar en (0, 1); se recibió {u}.")

    # Caso exacto por simetría
    if np.isclose(u, 0.5, rtol=0.0, atol=1e-15):
        return 0.0

    def f_root(x_val: float) -> float:
        return float(0.5 * (ndtr((x_val + 0.5 * d) / sigma) + ndtr((x_val - 0.5 * d) / sigma)) - u)

    half_span = 0.5 * d + 10.0 * sigma
    a = -half_span
    b = +half_span
    while f_root(a) > 0.0:
        a -= 5.0 * sigma
    while f_root(b) < 0.0:
        b += 5.0 * sigma

    return float(optimize.brentq(f_root, a, b, xtol=1e-13, rtol=1e-13, maxiter=200))


def initialize_worlds_deterministic(
    n_worlds: int,
    config: ConfigType,
    d: float,
    sigma: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inicializa N mundos determinísticamente por cuantiles con momento inicial nulo.

    Devuelve:
        (x0, p0): arreglos float64 de longitud N con x0 estrictamente creciente y p0 = 0.
    """
    if not isinstance(n_worlds, (int, np.integer)) or int(n_worlds) < 1:
        raise ValueError("n_worlds debe ser un entero >= 1.")
    n = int(n_worlds)
    cfg = normalize_config(config)
    if d < 0.0:
        raise ValueError("d debe ser >= 0.")
    if sigma <= 0.0:
        raise ValueError("sigma debe ser > 0.")

    u = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / float(n)

    if cfg == "1":
        x0 = -0.5 * d + sigma * ndtri(u)
    elif cfg == "2":
        x0 = +0.5 * d + sigma * ndtri(u)
    else:
        x0 = np.array([_mixture_quantile_brentq(float(ui), d=d, sigma=sigma) for ui in u], dtype=np.float64)

    p0 = np.zeros(n, dtype=np.float64)
    validate_world_positions(x0)
    if n > 1 and minimum_separation(x0) <= 0.0:
        raise RuntimeError("La separación mínima inicial no es estrictamente positiva.")
    return x0, p0


def verify_pdf_normalization(
    config: ConfigType,
    d: float,
    sigma: float,
    n_sigma_bounds: float = 12.0,
) -> Tuple[float, float]:
    """Verifica numéricamente int_{-inf}^{inf} P0^(C)(x) dx = 1 mediante cuadratura."""
    cfg = normalize_config(config)
    bound = 0.5 * d + n_sigma_bounds * sigma
    val, err = integrate.quad(
        lambda x_val: float(slit_pdf(x_val, config=cfg, d=d, sigma=sigma)),
        -bound,
        +bound,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    return float(val), float(err)
