"""Pruebas del motor simbólico SymPy y verificación del gradiente vectorizado."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from physics.miw_forces import finite_difference_gradient, interworld_forces, interworld_gradient
from physics.miw_hamiltonian import interworld_potential
from physics.symbolic_engine import MIWSymbolicEngine


def test_symbolic_n1_potential_is_zero() -> None:
    engine = MIWSymbolicEngine()
    _, u1 = engine.interworld_potential(1)
    assert u1 == 0


def test_symbolic_n2_potential_and_forces_exact() -> None:
    engine = MIWSymbolicEngine()
    xs, u2 = engine.interworld_potential(2)
    x1, x2 = xs
    expected_u2 = engine.hbar ** 2 / (4 * engine.m * (x2 - x1) ** 2)
    assert sp.simplify(u2 - expected_u2) == 0

    _, ps, dx_dt, dp_dt = engine.hamilton_equations(2)
    assert sp.simplify(dx_dt[0] - ps[0] / engine.m) == 0
    assert sp.simplify(dx_dt[1] - ps[1] / engine.m) == 0

    expected_f1 = -(engine.hbar ** 2) / (2 * engine.m * (x2 - x1) ** 3)
    expected_f2 = +(engine.hbar ** 2) / (2 * engine.m * (x2 - x1) ** 3)
    assert sp.simplify(dp_dt[0] - expected_f1) == 0
    assert sp.simplify(dp_dt[1] - expected_f2) == 0
    assert sp.simplify(dp_dt[0] + dp_dt[1]) == 0


@pytest.mark.parametrize(
    "x_config",
    [
        np.array([-1.2, 0.7]),
        np.array([-2.1, -0.3, 1.4]),
        np.array([-3.0, -1.2, 0.1, 0.9, 2.7]),
    ],
)
def test_vectorized_gradient_matches_sympy_and_fd(x_config: np.ndarray) -> None:
    engine = MIWSymbolicEngine()
    hbar, m = 1.0, 1.0

    u_sym = engine.evaluate_interworld_potential(x_config, hbar=hbar, m=m)
    u_num = interworld_potential(x_config, hbar=hbar, m=m)
    assert np.isclose(u_num, u_sym, rtol=1e-12, atol=1e-12)

    grad_sym = engine.evaluate_interworld_gradient(x_config, hbar=hbar, m=m)
    grad_vec = interworld_gradient(x_config, hbar=hbar, m=m)
    grad_fd = finite_difference_gradient(x_config, hbar=hbar, m=m, eps=1e-6)

    np.testing.assert_allclose(grad_vec, grad_sym, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_vec, grad_fd, rtol=1e-6, atol=1e-7)

    # Conservación exacta del momento total por fuerzas internas
    f_int = interworld_forces(x_config, hbar=hbar, m=m)
    assert abs(float(np.sum(f_int))) < 1e-12


def test_latex_export_complete() -> None:
    engine = MIWSymbolicEngine()
    eqs = engine.get_general_latex_equations()
    for key in [
        "hamiltonian",
        "reciprocal_separations",
        "interworld_potential",
        "hamilton_eom",
        "initial_densities",
        "initial_quantiles",
        "kde_density",
    ]:
        assert key in eqs and isinstance(eqs[key], str) and len(eqs[key]) > 10

    small_latex = engine.get_small_n_latex(2)
    assert "U_{2}" in small_latex["U_N"]
    assert "F_{1" in small_latex["F_1"]
    assert "F_{2" in small_latex["F_2"]

    sub_latex = engine.get_substituted_parameters_latex(41, 4.0, 0.5, 2.0, 0.005, 0.2)
    assert "N = 41" in sub_latex


def test_miw_core_modules_do_not_import_reference_qm() -> None:
    """Verifica aislamiento arquitectónico: el motor MIW nunca importa reference_qm."""
    physics_dir = Path(__file__).resolve().parents[1] / "physics"
    miw_files = [
        "symbolic_engine.py",
        "miw_hamiltonian.py",
        "miw_forces.py",
        "initial_conditions.py",
        "integrators.py",
        "density.py",
    ]
    for fname in miw_files:
        source = (physics_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "reference_qm" not in alias.name, f"{fname} importa reference_qm"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "reference_qm" not in mod, f"{fname} importa desde reference_qm"
