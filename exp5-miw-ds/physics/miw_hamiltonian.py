"""Hamiltoniano MIW unidimensional, potencial entre mundos y utilidades de unidades.

Implementación numérica sin infinitos mediante separaciones recíprocas:
    r_n = 1 / (x_{n+1} - x_n)   para n = 1, ..., N-1,
    r_0 = 0, r_N = 0,
    U_N(X) = (hbar^2 / (8 m)) * sum_{n=1}^N (r_n - r_{n-1})^2.

Unidades por defecto: adimensionales (hbar = 1.0, m = 1.0).
No importa ni utiliza ninguna función de onda.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np

# Constantes SI exactas (CODATA 2018) usadas únicamente en conversiones explícitas.
HBAR_SI_J_S: float = 1.054571817e-34  # J * s
C_SI_M_S: float = 299792458.0         # m / s
EV_TO_J: float = 1.602176634e-19      # J / eV
ELECTRON_MASS_KG: float = 9.1093837015e-31  # kg

DEFAULT_HBAR: float = 1.0
DEFAULT_MASS: float = 1.0
UNITS_LABEL: str = "dimensionless (hbar = 1, m = 1)"


class NumericalInstabilityError(RuntimeError):
    """Error explícito ante NaN, infinito o divergencia numérica."""


class WorldCrossingError(RuntimeError):
    """Error explícito cuando se viola el orden estricto x_1 < x_2 < ... < x_N."""


class OutOfValidityDomainError(RuntimeError):
    """Error explícito cuando una velocidad supera c en el modelo no relativista."""


def validate_world_positions(x: np.ndarray, min_separation_tol: float = 0.0) -> np.ndarray:
    """Valida finitud y orden estricto de las posiciones de los mundos.

    Lanza NumericalInstabilityError si hay NaN/Inf y WorldCrossingError si x_{n+1} <= x_n.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or x_arr.size < 1:
        raise ValueError("x debe ser un arreglo 1D con al menos 1 mundo.")
    if not np.all(np.isfinite(x_arr)):
        raise NumericalInstabilityError("Se detectaron valores NaN o infinitos en las posiciones x.")
    if x_arr.size > 1:
        diffs = np.diff(x_arr)
        if np.any(diffs <= min_separation_tol):
            min_diff = float(np.min(diffs))
            idx = int(np.argmin(diffs))
            raise WorldCrossingError(
                f"Violación del orden estricto de mundos en índice {idx}: "
                f"x[{idx + 1}] - x[{idx}] = {min_diff:.3e} <= {min_separation_tol:.3e}."
            )
    return x_arr


def validate_momenta(p: np.ndarray, n_worlds: int) -> np.ndarray:
    """Valida forma y finitud del vector de momentos."""
    p_arr = np.asarray(p, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size != n_worlds:
        raise ValueError(f"p debe ser un arreglo 1D de longitud {n_worlds}.")
    if not np.all(np.isfinite(p_arr)):
        raise NumericalInstabilityError("Se detectaron valores NaN o infinitos en los momentos p.")
    return p_arr


def reciprocal_separations(x: np.ndarray) -> np.ndarray:
    """Calcula el arreglo r de longitud N+1 con r[0]=0, r[N]=0 y r[1..N-1]=1/(x_{n+1}-x_n)."""
    x_arr = validate_world_positions(x)
    n_worlds = x_arr.size
    r = np.zeros(n_worlds + 1, dtype=np.float64)
    if n_worlds > 1:
        diffs = np.diff(x_arr)
        r[1:n_worlds] = 1.0 / diffs
    return r


def minimum_separation(x: np.ndarray) -> float:
    """Devuelve min_n (x_{n+1} - x_n) para N >= 2, o +inf para N = 1."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.size <= 1:
        return float("inf")
    return float(np.min(np.diff(x_arr)))


def interworld_potential(
    x: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
) -> float:
    """Calcula U_N(X) = (hbar^2 / (8 m)) * sum_{n=1}^N (r_n - r_{n-1})^2."""
    if m <= 0.0:
        raise ValueError("La masa m debe ser estrictamente positiva.")
    if hbar < 0.0:
        raise ValueError("hbar debe ser no negativo.")
    x_arr = validate_world_positions(x)
    if hbar == 0.0 or x_arr.size <= 1:
        return 0.0
    r = reciprocal_separations(x_arr)
    w = r[1:] - r[:-1]
    u_val = (hbar ** 2 / (8.0 * m)) * float(np.dot(w, w))
    if not np.isfinite(u_val):
        raise NumericalInstabilityError("El potencial inter-mundos U_N resultó no finito.")
    return u_val


def kinetic_energy(p: np.ndarray, m: float = DEFAULT_MASS) -> float:
    """Calcula la energía cinética total sum_n p_n^2 / (2m)."""
    if m <= 0.0:
        raise ValueError("La masa m debe ser estrictamente positiva.")
    p_arr = np.asarray(p, dtype=np.float64)
    if not np.all(np.isfinite(p_arr)):
        raise NumericalInstabilityError("Se detectaron momentos no finitos.")
    return float(np.dot(p_arr, p_arr) / (2.0 * m))


def zero_potential(x: np.ndarray) -> np.ndarray:
    """Potencial externo nulo V(x) = 0 (evolución libre después de las rendijas)."""
    return np.zeros_like(np.asarray(x, dtype=np.float64))


def harmonic_potential(x: np.ndarray, m: float = DEFAULT_MASS, omega: float = 1.0) -> np.ndarray:
    """Potencial armónico V(x) = 0.5 * m * omega^2 * x^2."""
    x_arr = np.asarray(x, dtype=np.float64)
    return 0.5 * m * (omega ** 2) * (x_arr ** 2)


def total_hamiltonian(
    x: np.ndarray,
    p: np.ndarray,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    v_ext: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> float:
    """Calcula H_N(X, P) = sum_n [p_n^2/(2m) + V(x_n)] + U_N(X)."""
    x_arr = validate_world_positions(x)
    p_arr = validate_momenta(p, x_arr.size)
    t_val = kinetic_energy(p_arr, m=m)
    v_val = 0.0 if v_ext is None else float(np.sum(v_ext(x_arr)))
    u_val = interworld_potential(x_arr, hbar=hbar, m=m)
    h_val = t_val + v_val + u_val
    if not np.isfinite(h_val):
        raise NumericalInstabilityError("El Hamiltoniano total H_N resultó no finito.")
    return h_val


@dataclass(frozen=True)
class PhysicalScale:
    """Escala física explícita para convertir unidades adimensionales (hbar=m=1) a SI.

    Dadas una masa m_kg [kg] y una longitud característica L0_m [m]:
      T0 = m_kg * L0_m^2 / hbar_SI   [s]
      v0 = hbar_SI / (m_kg * L0_m)   [m/s]
      p0 = hbar_SI / L0_m            [kg*m/s]
      E0 = hbar_SI^2 / (m_kg * L0_m^2) [J]
    """

    m_kg: float
    l0_m: float

    @property
    def t0_s(self) -> float:
        return self.m_kg * (self.l0_m ** 2) / HBAR_SI_J_S

    @property
    def v0_m_s(self) -> float:
        return HBAR_SI_J_S / (self.m_kg * self.l0_m)

    @property
    def p0_kg_m_s(self) -> float:
        return HBAR_SI_J_S / self.l0_m

    @property
    def e0_j(self) -> float:
        return (HBAR_SI_J_S ** 2) / (self.m_kg * (self.l0_m ** 2))

    @property
    def e0_ev(self) -> float:
        return self.e0_j / EV_TO_J

    @property
    def c_dimensionless(self) -> float:
        """Velocidad de la luz expresada en unidades de v0."""
        return C_SI_M_S / self.v0_m_s


def dimensionless_to_si(
    x_dimless: float,
    t_dimless: float,
    v_dimless: float,
    energy_dimless: float,
    scale: PhysicalScale,
) -> Dict[str, object]:
    """Convierte cantidades adimensionales (hbar=m=1) a unidades SI declaradas explícitamente."""
    v_m_s = v_dimless * scale.v0_m_s
    beta = abs(v_m_s) / C_SI_M_S
    return {
        "x_m": x_dimless * scale.l0_m,
        "x_unit": "m",
        "t_s": t_dimless * scale.t0_s,
        "t_unit": "s",
        "v_m_s": v_m_s,
        "v_unit": "m/s",
        "energy_J": energy_dimless * scale.e0_j,
        "energy_eV": energy_dimless * scale.e0_ev,
        "energy_units": ("J", "eV"),
        "v_over_c": beta,
        "nonrelativistic_valid": beta < 1.0,
    }


def check_nonrelativistic_speeds(
    p: np.ndarray,
    m: float = DEFAULT_MASS,
    c_limit: Optional[float] = None,
) -> float:
    """Devuelve max |v_n| y lanza OutOfValidityDomainError si supera c_limit."""
    v = np.asarray(p, dtype=np.float64) / m
    max_v = float(np.max(np.abs(v))) if v.size > 0 else 0.0
    if c_limit is not None and max_v > c_limit:
        raise OutOfValidityDomainError(
            f"fuera del dominio de validez: max|v| = {max_v:.6e} supera c = {c_limit:.6e}."
        )
    return max_v
