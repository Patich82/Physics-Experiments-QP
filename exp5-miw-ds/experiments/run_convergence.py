"""Fase 3: Estudio de convergencia con N in {41, 81, 161, 321} y sensibilidad a dt y h.

Mantiene fijos los parámetros físicos (d, sigma, T) y evalúa:
- E1(N) = integral |rho^(12)_N(x, T) - rho_ref(x, T)| dx
- A(N)  = integral |rho^(12)_N - 0.5*(rho^(1)_N + rho^(2)_N)| dx
- Posiciones de máximos y mínimos, separación media de franjas y visibilidad V
- Deriva máxima de energía y separación mínima entre mundos
- Dependencia respecto a dt y ancho de kernel h

Guarda CSV, JSON y figuras PNG en outputs/convergence/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.run_double_slit import recommended_dt_for_n
from physics.density import (
    classical_additive_density,
    reconstruct_density_kde,
    silverman_bandwidth,
)
from physics.initial_conditions import initialize_worlds_deterministic
from physics.integrators import integrate_velocity_verlet
from physics.metrics import evaluate_double_slit_metrics
from physics.miw_hamiltonian import (
    DEFAULT_HBAR,
    DEFAULT_MASS,
    UNITS_LABEL,
    NumericalInstabilityError,
    WorldCrossingError,
)
from physics.reference_qm import double_slit_density, double_slit_overlap


def run_convergence_experiment(
    n_values: List[int] | None = None,
    d: float = 5.0,
    sigma: float = 0.5,
    t_final: float = 2.5,
    h_values: List[float] | None = None,
    h_primary: float = 0.25,
    fringe_region: Tuple[float, float] = (-5.0, 5.0),
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    if n_values is None:
        n_values = [41, 81, 161, 321]
    if h_values is None:
        h_values = [0.15, 0.25, 0.40]

    out_dir = output_dir or (ROOT / "outputs" / "convergence")
    out_dir.mkdir(parents=True, exist_ok=True)

    x_grid = np.linspace(-12.0, 12.0, 2401, dtype=np.float64)
    rho_ref = double_slit_density(x_grid, t=t_final, d=d, sigma=sigma, hbar=DEFAULT_HBAR, m=DEFAULT_MASS)

    primary_rows: List[Dict[str, Any]] = []
    dt_h_rows: List[Dict[str, Any]] = []
    densities_for_plot: Dict[int, Dict[str, np.ndarray]] = {}

    for n_worlds in n_values:
        dt_base = recommended_dt_for_n(n_worlds, sigma=sigma)
        # Barrido de dos pasos temporales por cada N: dt_coarse = 1.6*dt_base y dt_fine = dt_base
        dt_candidates = [1.6 * dt_base, dt_base]

        for dt_idx, dt in enumerate(dt_candidates):
            is_fine = dt_idx == len(dt_candidates) - 1
            n_steps_est = max(1, int(round(t_final / dt)))
            save_every = max(1, n_steps_est // 100)

            res_by_cfg = {}
            run_error = None
            for cfg in ("1", "2", "12"):
                x0, p0 = initialize_worlds_deterministic(n_worlds=n_worlds, config=cfg, d=d, sigma=sigma)
                try:
                    res_by_cfg[cfg] = integrate_velocity_verlet(
                        x0,
                        p0,
                        t_final=t_final,
                        dt=dt,
                        hbar=DEFAULT_HBAR,
                        m=DEFAULT_MASS,
                        save_every=save_every,
                    )
                except (WorldCrossingError, NumericalInstabilityError) as exc:
                    run_error = f"C={cfg}: {type(exc).__name__}: {exc}"
                    break

            if run_error is not None:
                dt_h_rows.append(
                    {
                        "N": int(n_worlds),
                        "dt": float(dt),
                        "dt_level": "fine" if is_fine else "coarse",
                        "h": float(h_primary),
                        "h_label": f"{h_primary:.4f}",
                        "status": run_error,
                        "E1": float("nan"),
                        "E2": float("nan"),
                        "A": float("nan"),
                        "miw_n_maxima": 0,
                        "miw_mean_spacing": float("nan"),
                        "ref_mean_spacing": float("nan"),
                        "miw_visibility": float("nan"),
                        "ref_visibility": float("nan"),
                        "fringe_region": f"[{fringe_region[0]}, {fringe_region[1]}]",
                        "max_energy_drift_C12": float("nan"),
                        "max_rel_energy_drift_C12": float("nan"),
                        "min_sep_C12": float("nan"),
                        "runtime_s_total": float("nan"),
                        "miw_maxima_x": [],
                        "miw_minima_x": [],
                    }
                )
                continue

            x1_end = res_by_cfg["1"].x_traj[-1]
            x2_end = res_by_cfg["2"].x_traj[-1]
            x12_end = res_by_cfg["12"].x_traj[-1]

            h_silv = silverman_bandwidth(x12_end)
            h_list_run = list(h_values) + [h_silv]

            for h_idx, h_val in enumerate(h_list_run):
                h_label = f"{h_val:.4f}" if h_idx < len(h_values) else f"silverman({h_val:.4f})"
                rho_1 = reconstruct_density_kde(x_grid, x1_end, h=h_val)
                rho_2 = reconstruct_density_kde(x_grid, x2_end, h=h_val)
                rho_12 = reconstruct_density_kde(x_grid, x12_end, h=h_val)
                metrics = evaluate_double_slit_metrics(
                    x_grid=x_grid,
                    rho_12=rho_12,
                    rho_1=rho_1,
                    rho_2=rho_2,
                    rho_ref=rho_ref,
                    fringe_region=fringe_region,
                )

                row = {
                    "N": int(n_worlds),
                    "dt": float(dt),
                    "dt_level": "fine" if is_fine else "coarse",
                    "h": float(h_val),
                    "h_label": h_label,
                    "status": "ok",
                    "E1": metrics["E1"],
                    "E2": metrics["E2"],
                    "A": metrics["A"],
                    "miw_n_maxima": metrics["miw_fringes"]["n_maxima"],
                    "miw_mean_spacing": metrics["miw_fringes"]["mean_fringe_spacing"],
                    "ref_mean_spacing": metrics["ref_fringes"]["mean_fringe_spacing"],
                    "miw_visibility": metrics["miw_fringes"]["visibility"],
                    "ref_visibility": metrics["ref_fringes"]["visibility"],
                    "fringe_region": f"[{fringe_region[0]}, {fringe_region[1]}]",
                    "max_energy_drift_C12": res_by_cfg["12"].max_energy_drift,
                    "max_rel_energy_drift_C12": res_by_cfg["12"].max_rel_energy_drift,
                    "min_sep_C12": res_by_cfg["12"].min_separation_overall,
                    "runtime_s_total": (
                        res_by_cfg["1"].runtime_s
                        + res_by_cfg["2"].runtime_s
                        + res_by_cfg["12"].runtime_s
                    ),
                    "miw_maxima_x": metrics["miw_fringes"]["maxima_x"],
                    "miw_minima_x": metrics["miw_fringes"]["minima_x"],
                }
                dt_h_rows.append(row)

                if is_fine and np.isclose(h_val, h_primary, rtol=0.0, atol=1e-12):
                    primary_rows.append(row)
                    densities_for_plot[n_worlds] = {
                        "rho_12": rho_12,
                        "rho_ad": classical_additive_density(rho_1, rho_2),
                    }

    df_primary = pd.DataFrame(primary_rows)
    df_all = pd.DataFrame(dt_h_rows)

    df_primary.drop(columns=["miw_maxima_x", "miw_minima_x"]).to_csv(
        out_dir / "convergence_by_N.csv", index=False
    )
    df_all.drop(columns=["miw_maxima_x", "miw_minima_x"]).to_csv(
        out_dir / "sensitivity_dt_h.csv", index=False
    )

    # Figura 1: Densidades por N vs referencia cuántica
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(x_grid, rho_ref, "k-", lw=2.2, label="Ref. cuántica externa")
    for n_worlds in n_values:
        axes[0].plot(
            x_grid,
            densities_for_plot[n_worlds]["rho_12"],
            lw=1.4,
            label=f"MIW C=12 (N={n_worlds})",
        )
    axes[0].set_xlim(-9.0, 9.0)
    axes[0].set_xlabel("x (adimensional)")
    axes[0].set_ylabel("Densidad")
    axes[0].set_title(f"Densidades en T={t_final} (h={h_primary})")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df_primary["N"], df_primary["E1"], "o-", lw=1.8, label="E1(N) vs ref. cuántica")
    axes[1].plot(df_primary["N"], df_primary["A"], "s--", lw=1.6, label="A(N) error de aditividad")
    axes[1].set_xlabel("N (número de mundos)")
    axes[1].set_ylabel("Distancia L1")
    axes[1].set_title(f"Convergencia con N (h={h_primary}, dt fino)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "convergence_curves.png", dpi=150)
    plt.close(fig)

    # Figura 2: Sensibilidad de E1 respecto a h para cada N (en dt fino)
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.4))
    df_fine = df_all[df_all["dt_level"] == "fine"]
    for h_val in h_values:
        sub = df_fine[np.isclose(df_fine["h"], h_val)]
        ax2.plot(sub["N"], sub["E1"], "o-", label=f"h = {h_val:.2f}")
    ax2.set_xlabel("N (número de mundos)")
    ax2.set_ylabel("E1(N)")
    ax2.set_title("Sensibilidad de E1(N) respecto al ancho de kernel h")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out_dir / "sensitivity_kernel_h.png", dpi=150)
    plt.close(fig2)

    # Diagnóstico honesto de monotonía de E1(N)
    e1_vals = list(df_primary["E1"])
    monotone_decreasing = all(e1_vals[i + 1] < e1_vals[i] for i in range(len(e1_vals) - 1))

    summary = {
        "units": UNITS_LABEL,
        "params": {
            "N_values": n_values,
            "d": d,
            "sigma": sigma,
            "T": t_final,
            "h_values": h_values,
            "h_primary": h_primary,
            "fringe_region": list(fringe_region),
            "initial_qm_overlap": double_slit_overlap(d=d, sigma=sigma),
        },
        "e1_monotone_decreasing_at_h_primary": monotone_decreasing,
        "primary_table": primary_rows,
        "all_runs": dt_h_rows,
    }
    (out_dir / "convergence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_convergence_experiment()
    cols = [
        "N",
        "dt",
        "h",
        "E1",
        "A",
        "miw_n_maxima",
        "miw_mean_spacing",
        "ref_mean_spacing",
        "miw_visibility",
        "ref_visibility",
        "max_energy_drift_C12",
        "min_sep_C12",
        "runtime_s_total",
    ]
    print("=== TABLA PRINCIPAL DE CONVERGENCIA (h=0.25, dt fino) ===")
    print(pd.DataFrame(summary["primary_table"])[cols].to_string(index=False))
    print("\nE1 estrictamente decreciente con N:", summary["e1_monotone_decreasing_at_h_primary"])
