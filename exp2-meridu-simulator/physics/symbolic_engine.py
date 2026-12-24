"""Symbolic engine (Single Source of Truth) for the MERIDU 2D analogue-gravity simulator.

Defines the C-infinity double-slit wall geometry, local characteristic speed c_s(x, z),
Volovik background superfluid flow v_s(x, z), and Bogoliubov dispersion relation with a
fourth-order UV Lorentz-violating term. Hamilton's deterministic ray equations are derived
automatically via SymPy and compiled to vectorized NumPy callables.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# Default physical & geometric parameters (dimensionless natural units)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS: Dict[str, float] = {
    "c0": 1.0,         # Asymptotic characteristic speed c_s away from wall
    "Delta_c": 1.2,    # Fractional speed modulation amplitude inside the wall barrier
    "v_z0": 0.15,      # Asymptotic longitudinal background flow v_sz
    "v_x0": 0.12,      # Transverse shear/funneling flow amplitude near open slits
    "alpha_v": 0.85,   # Suppression factor of longitudinal flow inside solid wall
    "Lambda": 10.0,    # UV dispersion scale (Lorentz-breaking cutoff)
    "d": 2.4,          # Center-to-center slit separation (slits at x = -d/2, +d/2)
    "a": 0.45,         # Smooth Gaussian aperture half-width
    "sigma_z": 0.35,   # Smooth Gaussian wall half-thickness along z
    "s1": 1.0,         # Slit 1 switch (x = -d/2): 1.0 open, 0.0 closed
    "s2": 1.0,         # Slit 2 switch (x = +d/2): 1.0 open, 0.0 closed
}

PARAM_NAMES: Tuple[str, ...] = (
    "c0",
    "Delta_c",
    "v_z0",
    "v_x0",
    "alpha_v",
    "Lambda",
    "d",
    "a",
    "sigma_z",
    "s1",
    "s2",
)


def _merge_params(params: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """Merge user-supplied parameters with DEFAULT_PARAMS."""
    merged = dict(DEFAULT_PARAMS)
    if params is not None:
        for key in PARAM_NAMES:
            if key in params:
                merged[key] = float(params[key])
    return merged


@lru_cache(maxsize=1)
def build_symbolic_system() -> Dict[str, Any]:
    """Build and cache all SymPy symbols, fields, dispersion, and Hamilton equations."""
    # Phase-space coordinates
    x, z, kx, kz = sp.symbols("x z k_x k_z", real=True)

    # Physical & geometric parameters
    c0, Delta_c, v_z0, v_x0, alpha_v, Lambda = sp.symbols(
        "c_0 Delta_c v_{z0} v_{x0} alpha_v Lambda", real=True
    )
    d, a, sigma_z = sp.symbols("d a sigma_z", real=True, positive=True)
    s1, s2 = sp.symbols("s_1 s_2", real=True)

    param_symbols = (c0, Delta_c, v_z0, v_x0, alpha_v, Lambda, d, a, sigma_z, s1, s2)

    # C-infinity smoothed wall at z = 0 with two switchable slits at x = +/- d/2
    G_z = sp.exp(-(z**2) / (2 * sigma_z**2))
    A1 = sp.exp(-((x + d / 2) ** 2) / (2 * a**2))
    A2 = sp.exp(-((x - d / 2) ** 2) / (2 * a**2))

    # Wall barrier B(x, z) in [0, 1]: 1 on solid wall, 0 at open slit centers and far from z=0
    B = G_z * (1 - s1 * A1) * (1 - s2 * A2)

    # Local characteristic speed c_s(x, z)
    c_s = c0 * (1 + Delta_c * B)

    # Background superfluid flow v_s(x, z) = (v_sx, v_sz)
    # Parity-consistent: under x -> -x and (s1 <-> s2), v_sx -> -v_sx and v_sz -> +v_sz
    v_sx = v_x0 * G_z * (s1 * ((x + d / 2) / a) * A1 + s2 * ((x - d / 2) / a) * A2)
    v_sz = v_z0 * (1 - alpha_v * B)

    # Bogoliubov dispersion relation with fourth-order UV term
    k_sq = kx**2 + kz**2
    omega_intrinsic = sp.sqrt(c_s**2 * k_sq + (k_sq**2) / (Lambda**2))
    omega = v_sx * kx + v_sz * kz + omega_intrinsic

    # Hamilton's deterministic ray equations (automatically differentiated)
    dx_dt = sp.diff(omega, kx)
    dz_dt = sp.diff(omega, kz)
    dkx_dt = -sp.diff(omega, x)
    dkz_dt = -sp.diff(omega, z)

    return {
        "state_symbols": (x, z, kx, kz),
        "param_symbols": param_symbols,
        "G_z": G_z,
        "A1": A1,
        "A2": A2,
        "B": B,
        "c_s": c_s,
        "v_sx": v_sx,
        "v_sz": v_sz,
        "omega": omega,
        "dx_dt": dx_dt,
        "dz_dt": dz_dt,
        "dkx_dt": dkx_dt,
        "dkz_dt": dkz_dt,
    }


def get_latex_equations(params: Optional[Mapping[str, float]] = None) -> Dict[str, str]:
    """Return exact LaTeX representations of the symbolic model and Hamilton equations.

    Parameters
    ----------
    params : mapping of str -> float, optional
        If provided, numerical parameter values are formatted alongside the general
        symbolic equations for live UI rendering.
    """
    sys = build_symbolic_system()
    merged = _merge_params(params)

    equations: Dict[str, str] = {
        "wall_barrier": r"B(x, z) = " + sp.latex(sys["B"]),
        "c_s": r"c_s(x, z) = " + sp.latex(sys["c_s"]),
        "v_sx": r"v_{sx}(x, z) = " + sp.latex(sys["v_sx"]),
        "v_sz": r"v_{sz}(x, z) = " + sp.latex(sys["v_sz"]),
        "dispersion": r"\omega(x, z, k_x, k_z) = " + sp.latex(sys["omega"]),
        "dx_dt": r"\dot{x} = \frac{\partial \omega}{\partial k_x} = " + sp.latex(sys["dx_dt"]),
        "dz_dt": r"\dot{z} = \frac{\partial \omega}{\partial k_z} = " + sp.latex(sys["dz_dt"]),
        "dkx_dt": r"\dot{k}_x = -\frac{\partial \omega}{\partial x} = " + sp.latex(sys["dkx_dt"]),
        "dkz_dt": r"\dot{k}_z = -\frac{\partial \omega}{\partial z} = " + sp.latex(sys["dkz_dt"]),
    }

    if params is not None:
        param_summary = ", ".join(
            f"{sp.latex(sym)} = {merged[name]:.4g}"
            for sym, name in zip(sys["param_symbols"], PARAM_NAMES)
        )
        equations["params"] = param_summary

    return equations


@lru_cache(maxsize=1)
def _raw_lambdified_rhs() -> Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compile the 4 Hamiltonian RHS expressions once using SymPy lambdify with CSE."""
    sys = build_symbolic_system()
    args = sys["state_symbols"] + sys["param_symbols"]
    return sp.lambdify(
        args,
        (sys["dx_dt"], sys["dz_dt"], sys["dkx_dt"], sys["dkz_dt"]),
        modules="numpy",
        cse=True,
    )


@lru_cache(maxsize=1)
def _raw_lambdified_dispersion() -> Callable[..., np.ndarray]:
    """Compile omega(x, z, kx, kz) once using SymPy lambdify with CSE."""
    sys = build_symbolic_system()
    args = sys["state_symbols"] + sys["param_symbols"]
    return sp.lambdify(args, sys["omega"], modules="numpy", cse=True)


@lru_cache(maxsize=1)
def _raw_lambdified_fields() -> Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compile (B, c_s, v_sx, v_sz) once using SymPy lambdify with CSE."""
    sys = build_symbolic_system()
    x, z, _, _ = sys["state_symbols"]
    args = (x, z) + sys["param_symbols"]
    return sp.lambdify(
        args,
        (sys["B"], sys["c_s"], sys["v_sx"], sys["v_sz"]),
        modules="numpy",
        cse=True,
    )


def compile_hamiltonian_rhs(
    params: Optional[Mapping[str, float]] = None,
) -> Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return a vectorized NumPy callable for Hamilton's 4 ray equations.

    Usage
    -----
    - ``rhs = compile_hamiltonian_rhs(params)`` -> call ``rhs(x, z, kx, kz)``
    - ``rhs = compile_hamiltonian_rhs()`` -> call ``rhs(x, z, kx, kz)`` using
      ``DEFAULT_PARAMS``, or ``rhs(x, z, kx, kz, params_override)``.
    """
    raw_fn = _raw_lambdified_rhs()
    base_params = _merge_params(params)
    base_tuple = tuple(base_params[name] for name in PARAM_NAMES)

    def hamiltonian_rhs(
        x: np.ndarray | float,
        z: np.ndarray | float,
        kx: np.ndarray | float,
        kz: np.ndarray | float,
        override_params: Optional[Mapping[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if override_params is None:
            p_tuple = base_tuple
        else:
            merged = dict(base_params)
            for key in PARAM_NAMES:
                if key in override_params:
                    merged[key] = float(override_params[key])
            p_tuple = tuple(merged[name] for name in PARAM_NAMES)
        dx, dz, dkx, dkz = raw_fn(x, z, kx, kz, *p_tuple)
        return (
            np.asarray(dx, dtype=float),
            np.asarray(dz, dtype=float),
            np.asarray(dkx, dtype=float),
            np.asarray(dkz, dtype=float),
        )

    return hamiltonian_rhs


def compile_dispersion(
    params: Optional[Mapping[str, float]] = None,
) -> Callable[..., np.ndarray]:
    """Return a vectorized NumPy callable for omega(x, z, kx, kz)."""
    raw_fn = _raw_lambdified_dispersion()
    base_params = _merge_params(params)
    base_tuple = tuple(base_params[name] for name in PARAM_NAMES)

    def dispersion_fn(
        x: np.ndarray | float,
        z: np.ndarray | float,
        kx: np.ndarray | float,
        kz: np.ndarray | float,
        override_params: Optional[Mapping[str, float]] = None,
    ) -> np.ndarray:
        if override_params is None:
            p_tuple = base_tuple
        else:
            merged = dict(base_params)
            for key in PARAM_NAMES:
                if key in override_params:
                    merged[key] = float(override_params[key])
            p_tuple = tuple(merged[name] for name in PARAM_NAMES)
        return np.asarray(raw_fn(x, z, kx, kz, *p_tuple), dtype=float)

    return dispersion_fn


def compile_fields(
    params: Optional[Mapping[str, float]] = None,
) -> Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return a vectorized NumPy callable for (B, c_s, v_sx, v_sz) at (x, z)."""
    raw_fn = _raw_lambdified_fields()
    base_params = _merge_params(params)
    base_tuple = tuple(base_params[name] for name in PARAM_NAMES)

    def fields_fn(
        x: np.ndarray | float,
        z: np.ndarray | float,
        override_params: Optional[Mapping[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if override_params is None:
            p_tuple = base_tuple
        else:
            merged = dict(base_params)
            for key in PARAM_NAMES:
                if key in override_params:
                    merged[key] = float(override_params[key])
            p_tuple = tuple(merged[name] for name in PARAM_NAMES)
        B_val, cs_val, vsx_val, vsz_val = raw_fn(x, z, *p_tuple)
        return (
            np.asarray(B_val, dtype=float),
            np.asarray(cs_val, dtype=float),
            np.asarray(vsx_val, dtype=float),
            np.asarray(vsz_val, dtype=float),
        )

    return fields_fn


def group_velocity_ratio(
    k: np.ndarray | float,
    c_s: np.ndarray | float,
    Lambda: float,
) -> np.ndarray | float:
    """Intrinsic Bogoliubov group velocity ratio v_g(k) / c_s in the comoving frame.

    From omega_int(k) = sqrt(c_s^2 k^2 + k^4 / Lambda^2):
        v_g(k) / c_s = (1 + 2 u^2) / sqrt(1 + u^2),  where u = k / (Lambda * c_s).
    """
    k_arr = np.asarray(k, dtype=float)
    cs_arr = np.asarray(c_s, dtype=float)
    u_sq = (k_arr / (Lambda * cs_arr)) ** 2
    ratio = (1.0 + 2.0 * u_sq) / np.sqrt(1.0 + u_sq)
    if np.ndim(k) == 0 and np.ndim(c_s) == 0:
        return float(ratio)
    return ratio
