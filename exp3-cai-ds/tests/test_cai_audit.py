"""
Automated mathematical and numerical consistency audit for exp3-cai-ds.

NOTE: These tests verify mathematical and numerical software consistency
(bijection/reversibility, exact conservation, additive limit without
superdeterminism, non-additivity metrics under superdeterministic correlation,
resolution convergence, and symbolic derivations). They do NOT constitute a
physical validation of any foundational interpretation of quantum mechanics.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from scipy.linalg import expm

from physics import ca_engine
from physics.ca_engine import LatticeConfig, ReversibleDoubleSlitCA
from physics.metrics import (
    analyze_double_slit_experiment,
    compare_resolution_convergence,
)
from physics.symbolic_engine import (
    generate_lattice_rules_latex,
    generate_minimal_blocks_report,
)


# ---------------------------------------------------------------------------
# 1. Exact Reversibility (Bijection: U^{-1} = U^T, error == 0 bit-for-bit)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("slit_config", ["C1", "C2", "C12"])
@pytest.mark.parametrize("mode", ["mode_a", "mode_b"])
def test_exact_reversibility_bijection(slit_config: str, mode: str) -> None:
    """Applying T forward steps and T inverse steps must recover S(0) bit-for-bit."""
    cfg = LatticeConfig(nx=32, nz=32, z_src=8, z_wall=10, z_det=22, slit_sep=8, slit_width=2)
    ca = ReversibleDoubleSlitCA(cfg)
    wall_mask = ca.build_wall_mask(slit_config)  # type: ignore[arg-type]

    s0 = ca.build_initial_state(
        slit_config=slit_config,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
        correlation_eta=1.0,
    )
    T = 20

    state = s0.copy()
    for _ in range(T):
        state = ca.step_forward(state, wall_mask)

    for _ in range(T):
        state = ca.step_backward(state, wall_mask)

    max_abs_err = int(np.max(np.abs(state - s0)))
    assert max_abs_err == 0, f"Reversibility violated: max_abs_err={max_abs_err}"
    assert np.array_equal(state, s0), "Recovered ontological state differs from S(0)."


# ---------------------------------------------------------------------------
# 2. Strict Particle Conservation for all t in [0, T]
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["mode_a", "mode_b"])
def test_strict_particle_conservation(mode: str) -> None:
    """Total number of particles/excitations must be strictly invariant for all t in [0, T]."""
    cfg = LatticeConfig(nx=48, nz=48, z_src=12, z_wall=16, z_det=36, slit_sep=10, slit_width=4)
    ca = ReversibleDoubleSlitCA(cfg)
    runs = ca.run_all_configurations(mode=mode, correlation_eta=1.0)  # type: ignore[arg-type]

    for slit_name, result in runs.items():
        assert result.initial_total_particles > 0
        assert result.final_total_particles == result.initial_total_particles
        assert np.all(result.particle_history == result.initial_total_particles), (
            f"Conservation violated in {slit_name} ({mode}): "
            f"min={result.particle_history.min()}, max={result.particle_history.max()}"
        )


# ---------------------------------------------------------------------------
# 3. Additive Limit in Mode A (Local Independent => zero interference)
# ---------------------------------------------------------------------------
def test_additive_limit_mode_a() -> None:
    """
    In Mode A (Local Independent), verify:
        max_x |P^(12)(x) - (P^(1)(x) + P^(2)(x))| < eps_num
    demonstrating that without superdeterminism the local CA produces no interference.
    """
    eps_num = 1e-12
    cfg = LatticeConfig(nx=64, nz=64, z_src=16, z_wall=20, z_det=44, slit_sep=12, slit_width=4)
    ca = ReversibleDoubleSlitCA(cfg)
    runs_a = ca.run_all_configurations(mode="mode_a")
    metrics_a = analyze_double_slit_experiment(runs_a)

    assert metrics_a.max_abs_delta_12 < eps_num, (
        f"Mode A must be strictly additive, got max|Delta_12| = {metrics_a.max_abs_delta_12:.3e}"
    )

    # Also verify Mode B with eta = 0.0 reproduces Mode A bit-for-bit
    runs_b0 = ca.run_all_configurations(mode="mode_b", correlation_eta=0.0)
    assert np.array_equal(runs_a["C12"].detector_counts, runs_b0["C12"].detector_counts)


# ---------------------------------------------------------------------------
# 4. Non-Additivity Metrics in Mode B (Superdeterministic Phase Correlation)
# ---------------------------------------------------------------------------
def test_non_additivity_metrics_mode_b() -> None:
    """
    In Mode B (Superdeterministic correlation), verify that the metrics module
    explicitly reports non-zero Delta_12(x), positive visibility V, non-empty
    local maxima positions, and finite L2 error vs the external quantum reference.
    """
    cfg = LatticeConfig(nx=64, nz=64, z_src=16, z_wall=20, z_det=44, slit_sep=12, slit_width=4)
    ca = ReversibleDoubleSlitCA(cfg)

    runs_a = ca.run_all_configurations(mode="mode_a")
    metrics_a = analyze_double_slit_experiment(runs_a)

    runs_b = ca.run_all_configurations(mode="mode_b", correlation_eta=1.0)
    metrics_b = analyze_double_slit_experiment(runs_b)

    assert metrics_b.delta_12.size == cfg.nx
    assert metrics_b.max_abs_delta_12 > 1e-3, (
        f"Expected significant non-additivity in Mode B, got {metrics_b.max_abs_delta_12:.3e}"
    )
    assert metrics_b.peak_positions.size >= 2, (
        f"Expected multiple interference maxima in Mode B, got {metrics_b.peak_positions}"
    )
    assert 0.2 < metrics_b.visibility <= 1.0, (
        f"Expected clear fringe visibility in Mode B, got V={metrics_b.visibility:.4f}"
    )
    assert metrics_b.visibility > metrics_a.visibility, (
        f"Mode B visibility ({metrics_b.visibility:.4f}) should exceed Mode A ({metrics_a.visibility:.4f})"
    )
    assert np.isfinite(metrics_b.l2_error_vs_quantum) and metrics_b.l2_error_vs_quantum >= 0.0


# ---------------------------------------------------------------------------
# 5. Resolution Independence (Nx, Nz -> 2*Nx, 2*Nz L2 Convergence)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["mode_a", "mode_b"])
def test_resolution_independence_l2_convergence(mode: str, capsys: pytest.CaptureFixture[str]) -> None:
    """
    Double the lattice resolution (Nx, Nz) -> (2*Nx, 2*Nz) and verify L2
    convergence of the normalized screen density rho(u), u in [0, 1).
    """
    cfg_coarse = LatticeConfig(
        nx=48,
        nz=48,
        z_src=12,
        z_wall=16,
        z_det=34,
        slit_sep=10,
        slit_width=4,
        wavelength_lat=3.5,
    )
    cfg_fine = cfg_coarse.scaled(2)  # 96 x 96

    ca_coarse = ReversibleDoubleSlitCA(cfg_coarse)
    ca_fine = ReversibleDoubleSlitCA(cfg_fine)

    runs_coarse = ca_coarse.run_all_configurations(mode=mode, correlation_eta=1.0)  # type: ignore[arg-type]
    runs_fine = ca_fine.run_all_configurations(mode=mode, correlation_eta=1.0)  # type: ignore[arg-type]

    m_coarse = analyze_double_slit_experiment(runs_coarse)
    m_fine = analyze_double_slit_experiment(runs_fine)

    rel_l2 = compare_resolution_convergence(m_coarse.p12, m_fine.p12)
    print(f"\n[Resolution Audit | {mode}] (48x48 -> 96x96) relative L2 error = {rel_l2:.4f}")

    assert np.isfinite(rel_l2)
    assert rel_l2 < 0.25, f"Poor resolution convergence for {mode}: rel_l2={rel_l2:.4f}"


# ---------------------------------------------------------------------------
# 6. Symbolic Engine & Zero-RNG Rigor Audit
# ---------------------------------------------------------------------------
def test_symbolic_engine_minimal_blocks() -> None:
    """Verify exact U(tau), H_eff, unitarity, Hermiticity, and exp(-i H tau / hbar) = U."""
    blocks = generate_minimal_blocks_report((2, 3, 4))
    hbar = sp.Symbol("hbar", positive=True, real=True)
    tau = sp.Symbol("tau", positive=True, real=True)

    for n, block in blocks.items():
        assert block.is_orthogonal_reversible is True
        assert block.is_unitary is True
        assert block.is_hermitian is True
        assert len(block.energy_eigenvalues) == n
        assert len(block.latex_u) > 0
        assert len(block.latex_h_eff) > 0
        assert len(block.latex_reversibility) > 0

        # Numerical verification: exp(-i * H_eff * tau / hbar) == U
        h_num = np.array(
            block.effective_hamiltonian.subs({hbar: 1.0, tau: 1.0}).evalf(),
            dtype=np.complex128,
        )
        u_num = np.array(block.permutation_matrix.evalf(), dtype=np.complex128)
        u_reconstructed = expm(-1j * h_num)
        assert np.allclose(u_reconstructed, u_num, atol=1e-12), (
            f"exp(-i H_eff tau / hbar) failed to reconstruct U for N={n}"
        )

    rules = generate_lattice_rules_latex()
    assert "ontological_evolution" in rules
    assert "causal_speed_limit" in rules


def test_no_rng_in_ca_engine() -> None:
    """Audit source code of ca_engine.py to ensure zero usage of np.random or random."""
    source_path = Path(inspect.getfile(ca_engine))
    source_text = source_path.read_text(encoding="utf-8")
    # Strip docstring comments when checking actual code tokens, or check direct calls
    assert "np.random." not in source_text, "Forbidden np.random usage found in ca_engine.py"
    assert "import random" not in source_text, "Forbidden random module import in ca_engine.py"
