"""Symbolic engine v2 (Single Source of Truth) for the MERIDU 2D analogue-gravity simulator.

Implements the dimensionally consistent Bogoliubov dispersion relation in terms of
the dispersion parameter alpha_B = hbar / (2 * m*) [m^2 s^-1] and derived coherence
(healing) length xi = hbar / (sqrt(2) * m* * c_s) = sqrt(2) * alpha_B / c_s [m]:

    omega(x, z, k_x, k_z) = v_s(x, z) . k + sqrt(c_s^2(x, z) * k^2 + alpha_B^2 * k^4)

Hamilton's 4 deterministic ray equations are derived symbolically via SymPy and
compiled to vectorized NumPy callables with CSE. `get_latex_equations()` returns
compact symbolic forms without expanding exponentials inside the square root.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# Default physical & geometric parameters (v2: alpha_B replaces Lambda)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS: Dict[str, float] = {
    "c0": 1.0,         # Asymptotic characteristic speed c_s away from wall [m/s]
    "Delta_c": 1.2,    # Fractional speed modulation amplitude inside the wall barrier
    "v_z0": 0.15,      # Asymptotic longitudinal background flow v_sz [m/s]
    "v_x0": 0.12,      # Transverse shear/funneling flow amplitude near open slits [m/s]
    "alpha_v": 0.85,   # Suppression factor of longitudinal flow inside solid wall
    "alpha_B": 0.10,   # Bogoliubov dispersion parameter hbar/(2 m*) [m^2/s]
    "d": 2.4,          # Center-to-center slit separation (slits at x = -d/2, +d/2) [m]
    "a": 0.45,         # Smooth Gaussian aperture half-width [m]
    "sigma_z": 0.35,   # Smooth Gaussian wall half-thickness along z [m]
    "s1": 1.0,         # Slit 1 switch (x = -d/2): 1.0 open, 0.0 closed
    "s2": 1.0,         # Slit 2 switch (x = +d/2): 1.0 open, 0.0 closed
}

PARAM_NAMES: Tuple[str, ...] = (
    "c0",
    "Delta_c",
    "v_z0",
    "v_x0",
    "alpha_v",
    "alpha_B",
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


def coherence_length(alpha_B: float, c_s: np.ndarray | float) -> np.ndarray | float:
    """Derived healing / coherence length xi = hbar / (sqrt(2) m* c_s) = sqrt(2) * alpha_B / c_s."""
    cs_arr = np.asarray(c_s, dtype=float)
    xi = np.sqrt(2.0) * float(alpha_B) / cs_arr
    if np.ndim(c_s) == 0:
        return float(xi)
    return xi


@lru_cache(maxsize=1)
def build_symbolic_system() -> Dict[str, Any]:
    """Build and cache all SymPy symbols, fields, Bogoliubov dispersion, and Hamilton equations."""
    # Phase-space coordinates
    x, z, kx, kz = sp.symbols("x z k_x k_z", real=True)

    # Physical & geometric parameters
    c0, Delta_c, v_z0, v_x0, alpha_v = sp.symbols(
        "c_0 Delta_c v_{z0} v_{x0} alpha_v", real=True
    )
    alpha_B = sp.Symbol("alpha_B", real=True, positive=True)
    d, a, sigma_z = sp.symbols("d a sigma_z", real=True, positive=True)
    s1, s2 = sp.symbols("s_1 s_2", real=True)

    param_symbols = (c0, Delta_c, v_z0, v_x0, alpha_v, alpha_B, d, a, sigma_z, s1, s2)

    # C-infinity smoothed wall at z = 0 with two switchable slits at x = +/- d/2
    G_z = sp.exp(-(z**2) / (2 * sigma_z**2))
    A1 = sp.exp(-((x + d / 2) ** 2) / (2 * a**2))
    A2 = sp.exp(-((x - d / 2) ** 2) / (2 * a**2))

    # Wall barrier B(x, z) in [0, 1]
    B = G_z * (1 - s1 * A1) * (1 - s2 * A2)

    # Local sound speed c_s(x, z) and background superfluid flow v_s(x, z) = (v_sx, v_sz)
    c_s = c0 * (1 + Delta_c * B)
    v_sx = v_x0 * G_z * (s1 * ((x + d / 2) / a) * A1 + s2 * ((x - d / 2) / a) * A2)
    v_sz = v_z0 * (1 - alpha_v * B)

    # Dimensionally consistent Bogoliubov dispersion relation
    k_sq = kx**2 + kz**2
    omega_comoving = sp.sqrt(c_s**2 * k_sq + alpha_B**2 * k_sq**2)
    omega = v_sx * kx + v_sz * kz + omega_comoving

    # Exact Hamilton's ray equations (automatically differentiated)
    dx_dt = sp.diff(omega, kx)
    dz_dt = sp.diff(omega, kz)
    dkx_dt = -sp.diff(omega, x)
    dkz_dt = -sp.diff(omega, z)

    # Compact symbolic form using unevaluated field functions c_s(x,z), v_sx(x,z), v_sz(x,z)
    cs_fn = sp.Function("c_s")(x, z)
    vsx_fn = sp.Function("v_{sx}")(x, z)
    vsz_fn = sp.Function("v_{sz}")(x, z)
    omega_compact_int = sp.sqrt(cs_fn**2 * k_sq + alpha_B**2 * k_sq**2)
    omega_compact = vsx_fn * kx + vsz_fn * kz + omega_compact_int

    dx_dt_compact = sp.simplify(sp.diff(omega_compact, kx))
    dz_dt_compact = sp.simplify(sp.diff(omega_compact, kz))
    dkx_dt_compact = sp.simplify(-sp.diff(omega_compact, x))
    dkz_dt_compact = sp.simplify(-sp.diff(omega_compact, z))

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
        "omega_comoving": omega_comoving,
        "dx_dt": dx_dt,
        "dz_dt": dz_dt,
        "dkx_dt": dkx_dt,
        "dkz_dt": dkz_dt,
        "omega_compact": omega_compact,
        "dx_dt_compact": dx_dt_compact,
        "dz_dt_compact": dz_dt_compact,
        "dkx_dt_compact": dkx_dt_compact,
        "dkz_dt_compact": dkz_dt_compact,
    }


def get_latex_equations(params: Optional[Mapping[str, float]] = None) -> Dict[str, str]:
    """Return compact LaTeX representations of the Bogoliubov v2 model and Hamilton equations.

    Displays omega and Hamilton's equations compactly in terms of c_s(x, z) and v_s(x, z)
    without expanding the Gaussian exponentials inside the square root, and provides the
    field definitions B(x, z), c_s(x, z), v_sx(x, z), v_sz(x, z) separately.
    """
    sys = build_symbolic_system()
    merged = _merge_params(params)

    equations: Dict[str, str] = {
        "dispersion": (
            r"\omega(x, z, k_x, k_z) = \mathbf{v}_s(x, z)\cdot\mathbf{k} + "
            r"\sqrt{c_s^2(x, z)(k_x^2 + k_z^2) + \alpha_B^2 (k_x^2 + k_z^2)^2}"
        ),
        "coherence": (
            r"\alpha_B = \frac{\hbar}{2m^*}, \qquad "
            r"\xi = \frac{\hbar}{\sqrt{2}\,m^* c_s} = \frac{\sqrt{2}\,\alpha_B}{c_s}, \qquad "
            r"\frac{|\mathbf{v}_g - \mathbf{v}_s|}{c_s} = \frac{1 + (\xi k)^2}{\sqrt{1 + \frac{1}{2}(\xi k)^2}}"
        ),
        "dx_dt": r"\dot{x} = \frac{\partial \omega}{\partial k_x} = " + sp.latex(sys["dx_dt_compact"]),
        "dz_dt": r"\dot{z} = \frac{\partial \omega}{\partial k_z} = " + sp.latex(sys["dz_dt_compact"]),
        "dkx_dt": r"\dot{k}_x = -\frac{\partial \omega}{\partial x} = " + sp.latex(sys["dkx_dt_compact"]),
        "dkz_dt": r"\dot{k}_z = -\frac{\partial \omega}{\partial z} = " + sp.latex(sys["dkz_dt_compact"]),
        "wall_barrier": r"B(x, z) = " + sp.latex(sys["B"]),
        "c_s": r"c_s(x, z) = c_0\big(1 + \Delta_c\, B(x, z)\big)",
        "v_sx": (
            r"v_{sx}(x, z) = v_{x0}\, e^{-\frac{z^2}{2\sigma_z^2}}"
            r"\left[s_1 \frac{x + d/2}{a}\, e^{-\frac{(x+d/2)^2}{2a^2}} + "
            r"s_2 \frac{x - d/2}{a}\, e^{-\frac{(x-d/2)^2}{2a^2}}\right]"
        ),
        "v_sz": r"v_{sz}(x, z) = v_{z0}\big(1 - \alpha_v\, B(x, z)\big)",
    }

    if params is not None:
        xi_0 = float(coherence_length(merged["alpha_B"], merged["c0"]))
        param_summary = ",\\; ".join(
            f"{sp.latex(sym)} = {merged[name]:.4g}"
            for sym, name in zip(sys["param_symbols"], PARAM_NAMES)
        )
        equations["params"] = param_summary + rf",\; \xi_0 = {xi_0:.4g}"

    return equations


@lru_cache(maxsize=1)
def _raw_lambdified_rhs() -> Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compile the 4 exact Hamiltonian RHS expressions once using SymPy lambdify with CSE."""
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
    """Return a vectorized NumPy callable for Hamilton's 4 ray equations."""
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


def comoving_group_velocity_ratio(
    k: np.ndarray | float,
    c_s: np.ndarray | float,
    alpha_B: float,
) -> np.ndarray | float:
    """Intrinsic Bogoliubov group velocity ratio |v_g - v_s| / c_s in the comoving fluid frame.

    From Omega(k) = sqrt(c_s^2 k^2 + alpha_B^2 k^4):
        |v_g'| / c_s = (1 + 2 u^2) / sqrt(1 + u^2),  where u = alpha_B * k / c_s = xi * k / sqrt(2).
    """
    k_arr = np.asarray(k, dtype=float)
    cs_arr = np.asarray(c_s, dtype=float)
    u_sq = (float(alpha_B) * k_arr / cs_arr) ** 2
    ratio = (1.0 + 2.0 * u_sq) / np.sqrt(1.0 + u_sq)
    if np.ndim(k) == 0 and np.ndim(c_s) == 0:
        return float(ratio)
    return ratio
