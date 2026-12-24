"""
Symbolic mathematical engine for the Cellular Automaton Interpretation (CAI)
of Quantum Mechanics (Gerard 't Hooft).

Generates exact SymPy objects and LaTeX representations for:
  1. Minimal reversible Boolean permutation matrices U(tau) for N in {2, 3, 4}.
  2. Formal effective Hamiltonian H_eff = (i * hbar / tau) * ln(U).
  3. Exact reversibility / unitarity condition U^dagger U = U^T U = I.
  4. Local 2D reversible lattice update rules with causal speed c_red = a / tau.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import sympy as sp


@dataclass(frozen=True)
class SymbolicBlockResult:
    """Exact symbolic derivation for an N-state cyclic permutation block."""

    n_states: int
    permutation_matrix: sp.Matrix
    effective_hamiltonian: sp.Matrix
    energy_eigenvalues: List[sp.Expr]
    is_orthogonal_reversible: bool
    is_unitary: bool
    is_hermitian: bool
    latex_u: str
    latex_h_eff: str
    latex_spectrum: str
    latex_reversibility: str


def build_cyclic_permutation_matrix(n_states: int) -> sp.Matrix:
    """Construct the N x N Boolean cyclic permutation matrix U(tau)|s_k> = |s_{(k+1) mod N}>."""
    if n_states < 2:
        raise ValueError("n_states must be >= 2.")
    entries = [
        [sp.Integer(1) if row == (col + 1) % n_states else sp.Integer(0) for col in range(n_states)]
        for row in range(n_states)
    ]
    return sp.Matrix(entries)


def build_dft_matrix(n_states: int) -> sp.Matrix:
    """Construct the unitary N x N Discrete Fourier Transform matrix F in explicit Cartesian form."""
    omega = sp.expand_complex(sp.exp(2 * sp.pi * sp.I / n_states))
    scale = 1 / sp.sqrt(n_states)
    return sp.Matrix(
        [
            [sp.simplify(sp.expand_complex(scale * omega ** (j * k))) for k in range(n_states)]
            for j in range(n_states)
        ]
    )


def compute_effective_hamiltonian(n_states: int) -> SymbolicBlockResult:
    """
    Derive U(tau) and H_eff = (i * hbar / tau) * ln(U) symbolically for an N-state
    cyclic cogwheel block (N = 2, 3, 4, ...).

    Using the unitary DFT eigenbasis F where U = F * diag(exp(-i * 2*pi*m / N)) * F^dagger,
    the principal non-negative 't Hooft energy branch gives:
        E_m = (2 * pi * hbar / (N * tau)) * m,   m = 0, 1, ..., N - 1,
        H_eff = F * diag(E_0, ..., E_{N-1}) * F^dagger,
    which is strictly Hermitian and satisfies exp(-i * H_eff * tau / hbar) = U(tau).
    """
    hbar = sp.Symbol("hbar", positive=True, real=True)
    tau = sp.Symbol("tau", positive=True, real=True)

    U = build_cyclic_permutation_matrix(n_states)
    F = build_dft_matrix(n_states)
    F_dag = F.H

    eigenvalues = [sp.simplify(2 * sp.pi * hbar * m / (n_states * tau)) for m in range(n_states)]
    D_energy = sp.diag(*eigenvalues)
    H_eff = (F * D_energy * F_dag).applyfunc(lambda e: sp.simplify(sp.expand_complex(e)))

    # Exact symbolic checks
    eye_n = sp.eye(n_states)
    is_orthogonal = sp.simplify(U.T * U - eye_n) == sp.zeros(n_states)
    is_unitary = sp.simplify(U.H * U - eye_n) == sp.zeros(n_states)
    is_hermitian = (H_eff.H - H_eff).applyfunc(lambda e: sp.simplify(sp.expand_complex(e))) == sp.zeros(n_states)

    latex_u = rf"U_{{{n_states}}}(\tau) = {sp.latex(U)}"
    latex_h_eff = (
        rf"H_{{\text{{eff}}, {n_states}}} = \frac{{i\hbar}}{{\tau}}\ln\!\left(U_{{{n_states}}}(\tau)\right) = "
        rf"{sp.latex(H_eff)}"
    )
    spectrum_terms = ",\\; ".join(
        rf"E_{{{m}}} = {sp.latex(val)}" for m, val in enumerate(eigenvalues)
    )
    latex_spectrum = rf"\sigma(H_{{\text{{eff}}, {n_states}}}) = \left\{{{spectrum_terms}\right\}}"
    latex_reversibility = (
        rf"U_{{{n_states}}}^\dagger U_{{{n_states}}} = U_{{{n_states}}}^T U_{{{n_states}}} = "
        rf"{sp.latex(sp.simplify(U.T * U))} = I_{{{n_states}}}"
    )

    return SymbolicBlockResult(
        n_states=n_states,
        permutation_matrix=U,
        effective_hamiltonian=H_eff,
        energy_eigenvalues=eigenvalues,
        is_orthogonal_reversible=is_orthogonal,
        is_unitary=is_unitary,
        is_hermitian=is_hermitian,
        latex_u=latex_u,
        latex_h_eff=latex_h_eff,
        latex_spectrum=latex_spectrum,
        latex_reversibility=latex_reversibility,
    )


def generate_lattice_rules_latex() -> Dict[str, str]:
    """Return exact LaTeX formulations of the 2D reversible CA rules and causal constraints."""
    return {
        "ontological_evolution": (
            r"U(\tau)\,|s_k\rangle = |s_{P(k)}\rangle, \qquad "
            r"U^\dagger U = U^T U = I, \qquad U^{-1}(\tau) = U^T(\tau)"
        ),
        "effective_hamiltonian_definition": (
            r"U(\tau) = \exp\!\left(-\frac{i}{\hbar} H_{\text{eff}} \tau\right) "
            r"\;\Longleftrightarrow\; H_{\text{eff}} = \frac{i\hbar}{\tau}\ln U(\tau)"
        ),
        "causal_speed_limit": (
            r"c_{\text{red}} = \frac{a}{\tau}, \qquad "
            r"|\Delta x_i| + |\Delta z_j| = a \;\Longrightarrow\; v \le c_{\text{red}}"
        ),
        "step_decomposition": (
            r"U(\tau) = U_{\text{advect}} \circ U_{\text{scatter}}, \qquad "
            r"U^{-1}(\tau) = U_{\text{scatter}}^{-1} \circ U_{\text{advect}}^{-1}"
        ),
        "scatter_free_rule": (
            r"\phi = (q, r) \in \mathbb{Z}_Q \times \mathbb{Z}_R \cong \mathbb{Z}_M:\quad "
            r"r' = (r + 1) \bmod R, \quad "
            r"d' = \begin{cases} \sigma_q(d) & \text{if } r' \in \{0, |s_q|\} \text{ and } s_q \neq 0, \\ "
            r"d & \text{otherwise} \end{cases}"
        ),
        "scatter_wall_rule": (
            r"(x_i, z_j) \in \mathcal{W}(\mathcal{C}):\quad "
            r"(+z \leftrightarrow -z),\; (+x \leftrightarrow -x)"
        ),
        "advection_rule": (
            r"S_{t+1}(x_i + \mathbf{e}_d^{(x)},\, z_j + \mathbf{e}_d^{(z)},\, d,\, \phi) "
            r"= \widetilde{S}_t(x_i,\, z_j,\, d,\, \phi)"
        ),
        "superdeterminism_metric": (
            r"\Delta_{12}(x) = P^{(12)}(x) - \big(P^{(1)}(x) + P^{(2)}(x)\big), \qquad "
            r"V = \frac{I_{\max} - I_{\min}}{I_{\max} + I_{\min}}"
        ),
    }


def generate_minimal_blocks_report(sizes: tuple[int, ...] = (2, 3, 4)) -> Dict[int, SymbolicBlockResult]:
    """Compute symbolic permutation and effective Hamiltonian blocks for N in sizes."""
    return {n: compute_effective_hamiltonian(n) for n in sizes}
