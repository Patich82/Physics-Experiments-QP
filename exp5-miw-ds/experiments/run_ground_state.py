"""Fase 2: Validación del estado fundamental del oscilador armónico 1D en MIW.

Minimiza H_N(X, P=0) con V(x) = 0.5 * m * omega^2 * x^2 para varios N y compara
la energía media por mundo H_{N,min}/N contra el resultado del modelo MIW de juguete:
    E_N = (1 - 1/N) * hbar * omega / 2.

Nota científica:
Este experimento valida un caso estacionario concreto y NO demuestra convergencia
dinámica general.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import ndtri

from physics.density import reconstruct_density_kde, silverman_bandwidth
from physics.metrics import harmonic_ground_energy_per_world_toy, l1_distance
from physics.miw_forces import harmonic_force, interworld_gradient
from physics.miw_hamiltonian import (
    DEFAULT_HBAR,
    DEFAULT_MASS,
    harmonic_potential,
    interworld_potential,
    minimum_separation,
)
from physics.reference_qm import single_gaussian_density


def _unpack_ordered_positions(u: np.ndarray) -> np.ndarray:
    """Transforma u = [x_1, log(dx_1), ..., log(dx_{N-1})] en x estrictamente creciente."""
    if u.size == 1:
        return u.copy()
    x = np.empty_like(u, dtype=np.float64)
    x[0] = u[0]
    x[1:] = u[0] + np.cumsum(np.exp(u[1:]))
    return x


def _pack_ordered_positions(x: np.ndarray) -> np.ndarray:
    """Inversa de _unpack_ordered_positions para una configuración estrictamente ordenada."""
    if x.size == 1:
        return x.copy()
    u = np.empty_like(x, dtype=np.float64)
    u[0] = x[0]
    u[1:] = np.log(np.diff(x))
    return u


def minimize_harmonic_ground_state(
    n_worlds: int,
    hbar: float = DEFAULT_HBAR,
    m: float = DEFAULT_MASS,
    omega: float = 1.0,
    gtol: float = 1e-12,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Minimiza H_N(X, P=0) en coordenadas log-espaciadas para garantizar orden estricto."""
    sigma_gs = np.sqrt(hbar / (2.0 * m * omega))
    if n_worlds == 1:
        return np.array([0.0]), {
            "N": 1,
            "H_min": 0.0,
            "H_per_world": 0.0,
            "E_toy": 0.0,
            "abs_error_vs_toy": 0.0,
            "rel_error_vs_toy": 0.0,
            "grad_inf_norm": 0.0,
            "min_sep": float("inf"),
            "optimizer_success": True,
            "optimizer_nit": 0,
            "optimizer_message": "trivial N=1",
            "runtime_s": 0.0,
        }

    # Inicialización determinista por cuantiles de la gaussiana del estado fundamental
    probs = (np.arange(1, n_worlds + 1, dtype=np.float64) - 0.5) / float(n_worlds)
    x_init = sigma_gs * ndtri(probs)
    u_init = _pack_ordered_positions(x_init)

    def objective_and_grad(u: np.ndarray) -> Tuple[float, np.ndarray]:
        x = _unpack_ordered_positions(u)
        val = float(np.sum(harmonic_potential(x, m=m, omega=omega))) + interworld_potential(
            x, hbar=hbar, m=m
        )
        grad_x = -harmonic_force(x, m=m, omega=omega) + interworld_gradient(x, hbar=hbar, m=m)
        # Regla de la cadena respecto a u = [x_1, log(dx_1), ..., log(dx_{N-1})]
        rev_cumsum = np.cumsum(grad_x[::-1])[::-1]
        grad_u = np.empty_like(u)
        grad_u[0] = rev_cumsum[0]
        grad_u[1:] = np.exp(u[1:]) * rev_cumsum[1:]
        return val, grad_u

    t0 = time.perf_counter()
    res = optimize.minimize(
        objective_and_grad,
        u_init,
        method="L-BFGS-B",
        jac=True,
        options={"gtol": gtol, "ftol": 1e-15, "maxiter": 20000, "maxfun": 40000},
    )
    runtime_s = time.perf_counter() - t0

    x_opt = _unpack_ordered_positions(res.x)
    h_min = float(res.fun)
    h_per_world = h_min / float(n_worlds)
    e_toy = harmonic_ground_energy_per_world_toy(n_worlds, hbar=hbar, omega=omega)
    abs_err = abs(h_per_world - e_toy)
    rel_err = abs_err / e_toy if e_toy > 0.0 else abs_err
    grad_x_opt = -harmonic_force(x_opt, m=m, omega=omega) + interworld_gradient(
        x_opt, hbar=hbar, m=m
    )

    info: Dict[str, object] = {
        "N": int(n_worlds),
        "H_min": h_min,
        "H_per_world": h_per_world,
        "E_toy": e_toy,
        "E_qm_exact": 0.5 * hbar * omega,
        "abs_error_vs_toy": abs_err,
        "rel_error_vs_toy": rel_err,
        "abs_error_vs_qm": abs(h_per_world - 0.5 * hbar * omega),
        "grad_inf_norm": float(np.max(np.abs(grad_x_opt))),
        "min_sep": minimum_separation(x_opt),
        "x_min": float(x_opt[0]),
        "x_max": float(x_opt[-1]),
        "optimizer_method": "L-BFGS-B",
        "optimizer_gtol": gtol,
        "optimizer_success": bool(res.success),
        "optimizer_nit": int(res.nit),
        "optimizer_message": str(res.message),
        "runtime_s": float(runtime_s),
    }
    return x_opt, info


def run_ground_state_experiment(
    n_list: List[int] | None = None,
    omega: float = 1.0,
    output_dir: Path | None = None,
) -> Dict[str, object]:
    if n_list is None:
        n_list = [2, 5, 11, 21, 41, 81, 161]
    out_dir = output_dir or (ROOT / "outputs" / "ground_state")
    out_dir.mkdir(parents=True, exist_ok=True)

    sigma_gs = np.sqrt(DEFAULT_HBAR / (2.0 * DEFAULT_MASS * omega))
    x_grid = np.linspace(-5.0, 5.0, 2001)
    rho_qm_gs = single_gaussian_density(x_grid, t=0.0, mu=0.0, sigma=sigma_gs)

    rows = []
    configs: Dict[str, List[float]] = {}
    kde_curves: Dict[int, np.ndarray] = {}

    for n in n_list:
        x_opt, info = minimize_harmonic_ground_state(n, omega=omega)
        h_bw = silverman_bandwidth(x_opt)
        rho_miw = reconstruct_density_kde(x_grid, x_opt, h=h_bw)
        l1_gs = l1_distance(x_grid, rho_miw, rho_qm_gs)
        info["kde_bandwidth_silverman"] = h_bw
        info["l1_error_vs_gaussian_gs"] = l1_gs
        rows.append(info)
        configs[str(n)] = [float(v) for v in x_opt]
        kde_curves[n] = rho_miw

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ground_state_results.csv", index=False)

    # Gráficas de convergencia y densidad
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(df["N"], df["H_per_world"], "o-", label="MIW numérico H_{N,min}/N")
    axes[0].plot(df["N"], df["E_toy"], "x--", label="Fórmula modelo de juguete (1-1/N)ħω/2")
    axes[0].axhline(0.5 * omega, color="k", ls=":", label="Límite cuántico ħω/2 = 0.5")
    axes[0].set_xlabel("N (número de mundos)")
    axes[0].set_ylabel("Energía media por mundo")
    axes[0].set_title("Estado fundamental del oscilador armónico")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_grid, rho_qm_gs, "k-", lw=2.2, label="Densidad gaussiana esperada |ψ₀|²")
    for n_plot in [11, 41, 161]:
        if n_plot in kde_curves:
            axes[1].plot(x_grid, kde_curves[n_plot], "--", lw=1.4, label=f"MIW KDE (N={n_plot})")
    axes[1].set_xlabel("x (adimensional)")
    axes[1].set_ylabel("Densidad de probabilidad")
    axes[1].set_title("Comparación de densidad estacionaria")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "ground_state_validation.png", dpi=150)
    plt.close(fig)

    summary = {
        "units": "dimensionless (hbar = 1, m = 1)",
        "omega": omega,
        "note": "Validación de caso estacionario concreto; no demuestra convergencia dinámica general.",
        "results": rows,
        "world_configurations_sample": {k: configs[k] for k in ["2", "5", "11"] if k in configs},
    }
    (out_dir / "ground_state_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_ground_state_experiment()
    df_print = pd.DataFrame(summary["results"])[
        [
            "N",
            "H_per_world",
            "E_toy",
            "abs_error_vs_toy",
            "rel_error_vs_toy",
            "grad_inf_norm",
            "l1_error_vs_gaussian_gs",
            "optimizer_success",
        ]
    ]
    print(df_print.to_string(index=False))
