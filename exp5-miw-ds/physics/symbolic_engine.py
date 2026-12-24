"""Motor simbólico (SymPy) como fuente única de verdad para el modelo MIW-DS.

Referencias documentales:
- Hall, Deckert y Wiseman, Phys. Rev. X 4, 041013 (2014), arXiv:1402.6144 (ecs. 18 y 23).
- Herrmann, Hall, Wiseman y Deckert, arXiv:1712.01918v3.
- Ghadimi, Hall y Wiseman, Entropy 20, 567 (2018), arXiv:1807.01568.

Reglas de diseño:
- Sin función de onda en la dinámica MIW.
- Cálculo simbólico en un solo proceso (sin ProcessPoolExecutor ni paralelismo con lambdify).
- Unidades adimensionales por defecto: hbar = 1, m = 1.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp


class MIWSymbolicEngine:
    """Genera el Hamiltoniano, potencial MIW, ecuaciones de Hamilton y LaTeX exacto."""

    def __init__(self) -> None:
        self.hbar = sp.Symbol("hbar", positive=True, real=True)
        self.m = sp.Symbol("m", positive=True, real=True)
        self.omega = sp.Symbol("omega", positive=True, real=True)
        self.d = sp.Symbol("d", positive=True, real=True)
        self.sigma = sp.Symbol("sigma", positive=True, real=True)
        self.x_sym = sp.Symbol("x", real=True)
        self.t_sym = sp.Symbol("t", real=True)
        self.N_sym = sp.Symbol("N", integer=True, positive=True)

    def create_phase_space_symbols(self, n_worlds: int) -> Tuple[List[sp.Symbol], List[sp.Symbol]]:
        """Crea símbolos reales ordenados x_1..x_N y p_1..p_N."""
        if n_worlds < 1:
            raise ValueError("n_worlds debe ser un entero >= 1.")
        xs = [sp.Symbol(f"x_{i}", real=True) for i in range(1, n_worlds + 1)]
        ps = [sp.Symbol(f"p_{i}", real=True) for i in range(1, n_worlds + 1)]
        return xs, ps

    def reciprocal_separations(self, xs: List[sp.Symbol]) -> List[sp.Expr]:
        """Calcula r_0, r_1, ..., r_N con r_0 = 0, r_N = 0 y r_n = 1/(x_{n+1} - x_n)."""
        n_worlds = len(xs)
        r: List[sp.Expr] = [sp.Integer(0)]
        for idx in range(n_worlds - 1):
            r.append(sp.Integer(1) / (xs[idx + 1] - xs[idx]))
        r.append(sp.Integer(0))
        return r

    def interworld_potential(self, n_worlds: int) -> Tuple[List[sp.Symbol], sp.Expr]:
        """Construye U_N(X) = (hbar^2 / (8 m)) * sum_{n=1}^N (r_n - r_{n-1})^2."""
        xs, _ = self.create_phase_space_symbols(n_worlds)
        r = self.reciprocal_separations(xs)
        u_sum = sp.Integer(0)
        for n in range(1, n_worlds + 1):
            u_sum += (r[n] - r[n - 1]) ** 2
        u_expr = (self.hbar ** 2 / (8 * self.m)) * u_sum
        return xs, sp.simplify(u_expr)

    def hamiltonian(
        self,
        n_worlds: int,
        external_potential: Optional[Callable[[sp.Symbol], sp.Expr]] = None,
    ) -> Tuple[List[sp.Symbol], List[sp.Symbol], sp.Expr]:
        """Construye H_N(X, P) = sum_n [p_n^2/(2m) + V(x_n)] + U_N(X)."""
        xs, ps = self.create_phase_space_symbols(n_worlds)
        _, u_expr = self.interworld_potential(n_worlds)
        kinetic = sum(p ** 2 / (2 * self.m) for p in ps)
        if external_potential is None:
            v_ext = sp.Integer(0)
        else:
            v_ext = sum(external_potential(x) for x in xs)
        h_expr = kinetic + v_ext + u_expr
        return xs, ps, h_expr

    def hamilton_equations(
        self,
        n_worlds: int,
        external_potential: Optional[Callable[[sp.Symbol], sp.Expr]] = None,
    ) -> Tuple[List[sp.Symbol], List[sp.Symbol], List[sp.Expr], List[sp.Expr]]:
        """Devuelve (xs, ps, dx_dt, dp_dt) a partir de las ecuaciones de Hamilton."""
        xs, ps, h_expr = self.hamiltonian(n_worlds, external_potential=external_potential)
        dx_dt = [sp.diff(h_expr, p) for p in ps]
        dp_dt = [-sp.diff(h_expr, x) for x in xs]
        return xs, ps, dx_dt, dp_dt

    def interworld_gradient(self, n_worlds: int) -> Tuple[List[sp.Symbol], List[sp.Expr]]:
        """Calcula el gradiente simbólico dU_N/dx_k para k = 1, ..., N."""
        xs, u_expr = self.interworld_potential(n_worlds)
        grad = [sp.diff(u_expr, x) for x in xs]
        return xs, grad

    def evaluate_interworld_potential(
        self,
        x_vals: np.ndarray,
        hbar: float = 1.0,
        m: float = 1.0,
    ) -> float:
        """Evalúa U_N simbólicamente en un punto numérico (uso en validación para N pequeño)."""
        x_arr = np.asarray(x_vals, dtype=float)
        xs, u_expr = self.interworld_potential(len(x_arr))
        subs = {self.hbar: float(hbar), self.m: float(m)}
        for sym, val in zip(xs, x_arr):
            subs[sym] = float(val)
        return float(u_expr.evalf(subs=subs))

    def evaluate_interworld_gradient(
        self,
        x_vals: np.ndarray,
        hbar: float = 1.0,
        m: float = 1.0,
    ) -> np.ndarray:
        """Evalúa dU_N/dx simbólicamente en un punto numérico (validación para N pequeño)."""
        x_arr = np.asarray(x_vals, dtype=float)
        xs, grad = self.interworld_gradient(len(x_arr))
        subs = {self.hbar: float(hbar), self.m: float(m)}
        for sym, val in zip(xs, x_arr):
            subs[sym] = float(val)
        return np.array([float(g.evalf(subs=subs)) for g in grad], dtype=float)

    def get_general_latex_equations(self) -> Dict[str, str]:
        """Exporta el conjunto de ecuaciones generales en LaTeX exacto para la interfaz."""
        return {
            "hamiltonian": (
                r"H_N(X, P) = \sum_{n=1}^{N} \left[ \frac{p_n^2}{2m} + V(x_n) \right] + U_N(X)"
            ),
            "reciprocal_separations": (
                r"r_n = \frac{1}{x_{n+1} - x_n} \quad (n = 1, \dots, N-1), "
                r"\qquad r_0 = 0, \quad r_N = 0"
            ),
            "interworld_potential": (
                r"U_N(X) = \frac{\hbar^2}{8m} \sum_{n=1}^{N} \left( r_n - r_{n-1} \right)^2"
            ),
            "hamilton_eom": (
                r"\frac{dx_n}{dt} = \frac{p_n}{m}, \qquad "
                r"\frac{dp_n}{dt} = -V'(x_n) - \frac{\partial U_N}{\partial x_n}"
            ),
            "initial_densities": (
                r"G_\sigma(x) = \frac{1}{\sqrt{2\pi}\,\sigma}\exp\!\left(-\frac{x^2}{2\sigma^2}\right), \quad "
                r"P_0^{(1)}(x) = G_\sigma\!\left(x + \frac{d}{2}\right), \quad "
                r"P_0^{(2)}(x) = G_\sigma\!\left(x - \frac{d}{2}\right), \quad "
                r"P_0^{(12)}(x) = \frac{1}{2}\left[P_0^{(1)}(x) + P_0^{(2)}(x)\right]"
            ),
            "initial_quantiles": (
                r"x_n^{(C)}(0) = F_C^{-1}\!\left(\frac{n - 1/2}{N}\right), \qquad "
                r"p_n^{(C)}(0) = 0, \qquad n = 1, \dots, N"
            ),
            "kde_density": (
                r"\rho_{N,h}^{(C)}(x, t) = \frac{1}{N} \sum_{n=1}^{N} K_h\!\left(x - x_n^{(C)}(t)\right), "
                r"\qquad K_h(u) = \frac{1}{\sqrt{2\pi}\,h}\exp\!\left(-\frac{u^2}{2h^2}\right)"
            ),
        }

    def get_small_n_latex(self, n_worlds: int = 2) -> Dict[str, str]:
        """Exporta U_N y fuerzas internas exactas de SymPy en LaTeX para N pequeño."""
        xs, u_expr = self.interworld_potential(n_worlds)
        _, grad = self.interworld_gradient(n_worlds)
        forces = [sp.simplify(-g) for g in grad]
        result = {
            "U_N": rf"U_{{{n_worlds}}} = {sp.latex(u_expr)}",
        }
        for idx, f_expr in enumerate(forces, start=1):
            result[f"F_{idx}"] = rf"F_{{{idx},\mathrm{{int}}}} = {sp.latex(f_expr)}"
        return result

    def get_substituted_parameters_latex(
        self,
        n_worlds: int,
        d_val: float,
        sigma_val: float,
        t_final: float,
        dt: float,
        h_kernel: float,
        hbar: float = 1.0,
        m: float = 1.0,
    ) -> str:
        """Devuelve en LaTeX la sustitución explícita de parámetros adimensionales."""
        return (
            rf"\text{{Unidades adimensionales: }} \hbar = {hbar:g},\; m = {m:g},\; V(x) = 0 \\ "
            rf"N = {n_worlds},\quad d = {d_val:.4g},\quad \sigma = {sigma_val:.4g},\quad "
            rf"T = {t_final:.4g},\quad \Delta t = {dt:.4g},\quad h = {h_kernel:.4g}"
        )
