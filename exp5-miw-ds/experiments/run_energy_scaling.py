"""Fase 4: Estudio de escalado energético (ley de de Broglie paraxial).

Mantiene fija la geometría (D, d, sigma) y varía la energía longitudinal E_0
dentro del régimen no relativista:
    p_z = sqrt(2 * m * E_0)
    T   = D * m / p_z

Comprueba si la separación entre franjas de MIW-DS recupera:
    Delta_x ~ D * h / (p_z * d) = (2 * pi * hbar * D) / (p_z * d)  =>  Delta_x ~ E_0^(-1/2).

Realiza regresión lineal de log(Delta_x) frente a log(E_0) y reporta pendiente,
intervalo de confianza al 95 %, residuos, rango utilizado y error de estimación.
No fuerza una pendiente de -0.5; declara fallo explícito si el modelo no supera la prueba.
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
from scipy import stats

from experiments.run_double_slit import recommended_dt_for_n
from physics.density import reconstruct_density_kde
from physics.initial_conditions import initialize_worlds_deterministic
from physics.integrators import integrate_velocity_verlet
from physics.metrics import find_fringe_metrics
from physics.miw_hamiltonian import DEFAULT_HBAR, DEFAULT_MASS, UNITS_LABEL
from physics.reference_qm import double_slit_density


def _fit_log_log_scaling(e0_arr: np.ndarray, dx_arr: np.ndarray) -> Dict[str, Any]:
    """Ajuste lineal log(Delta_x) = a + b * log(E_0) con IC 95 % y residuos."""
    valid = np.isfinite(e0_arr) & np.isfinite(dx_arr) & (e0_arr > 0.0) & (dx_arr > 0.0)
    x = np.log(e0_arr[valid])
    y = np.log(dx_arr[valid])
    n_pts = int(x.size)
    if n_pts < 3:
        return {
            "valid_points": n_pts,
            "slope": float("nan"),
            "intercept": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "r_squared": float("nan"),
            "residuals_log": [],
            "contains_minus_half": False,
        }

    reg = stats.linregress(x, y)
    t_crit = float(stats.t.ppf(0.975, df=n_pts - 2))
    ci_low = float(reg.slope - t_crit * reg.stderr)
    ci_high = float(reg.slope + t_crit * reg.stderr)
    y_pred = reg.intercept + reg.slope * x
    residuals = [float(v) for v in (y - y_pred)]
    return {
        "valid_points": n_pts,
        "slope": float(reg.slope),
        "stderr_slope": float(reg.stderr),
        "intercept": float(reg.intercept),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "r_squared": float(reg.rvalue ** 2),
        "p_value": float(reg.pvalue),
        "residuals_log": residuals,
        "contains_minus_half": bool(ci_low <= -0.5 <= ci_high),
    }


def run_energy_scaling_experiment(
    n_worlds: int = 81,
    d: float = 5.0,
    sigma: float = 0.5,
    detector_distance_D: float = 12.0,
    e0_values: List[float] | None = None,
    h_kernel: float = 0.25,
    dt: float | None = None,
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    if e0_values is None:
        e0_values = [4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 25.0]
    if dt is None:
        dt = recommended_dt_for_n(n_worlds, sigma=sigma)

    out_dir = output_dir or (ROOT / "outputs" / "energy_scaling")
    out_dir.mkdir(parents=True, exist_ok=True)

    x_grid = np.linspace(-18.0, 18.0, 3601, dtype=np.float64)
    x0_12, p0_12 = initialize_worlds_deterministic(n_worlds=n_worlds, config="12", d=d, sigma=sigma)

    rows: List[Dict[str, Any]] = []
    for e0 in e0_values:
        p_z = float(np.sqrt(2.0 * DEFAULT_MASS * e0))
        t_flight = float(detector_distance_D * DEFAULT_MASS / p_z)
        # Predicción paraxial asintótica de de Broglie: Delta_x = D * (2*pi*hbar) / (p_z * d)
        dx_de_broglie = float(detector_distance_D * (2.0 * np.pi * DEFAULT_HBAR) / (p_z * d))

        n_steps_est = max(1, int(round(t_flight / dt)))
        save_every = max(1, n_steps_est // 50)
        res = integrate_velocity_verlet(
            x0_12,
            p0_12,
            t_final=t_flight,
            dt=dt,
            hbar=DEFAULT_HBAR,
            m=DEFAULT_MASS,
            save_every=save_every,
        )

        rho_miw = reconstruct_density_kde(x_grid, res.x_traj[-1], h=h_kernel)
        rho_ref = double_slit_density(
            x_grid, t=t_flight, d=d, sigma=sigma, hbar=DEFAULT_HBAR, m=DEFAULT_MASS
        )

        # Región de análisis proporcional a la anchura esperada de franjas (al menos +-2.2*dx_de_broglie)
        half_reg = max(5.0, 2.2 * dx_de_broglie)
        region: Tuple[float, float] = (-half_reg, +half_reg)

        fm_miw = find_fringe_metrics(x_grid, rho_miw, region=region, prominence_fraction=0.02)
        fm_ref = find_fringe_metrics(x_grid, rho_ref, region=region, prominence_fraction=0.02)

        dx_miw = fm_miw["mean_fringe_spacing"]
        dx_ref = fm_ref["mean_fringe_spacing"]

        rows.append(
            {
                "E0": float(e0),
                "p_z": p_z,
                "T": t_flight,
                "dx_de_broglie": dx_de_broglie,
                "dx_miw": dx_miw,
                "dx_miw_std": fm_miw["std_fringe_spacing"],
                "dx_ref_qm": dx_ref,
                "dx_ref_std": fm_ref["std_fringe_spacing"],
                "miw_rel_err_vs_de_broglie": (
                    abs(dx_miw - dx_de_broglie) / dx_de_broglie
                    if np.isfinite(dx_miw)
                    else float("nan")
                ),
                "miw_n_maxima": fm_miw["n_maxima"],
                "ref_n_maxima": fm_ref["n_maxima"],
                "miw_visibility": fm_miw["visibility"],
                "ref_visibility": fm_ref["visibility"],
                "max_energy_drift": res.max_energy_drift,
                "min_sep": res.min_separation_overall,
                "runtime_s": res.runtime_s,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "energy_scaling_results.csv", index=False)

    e0_arr = df["E0"].to_numpy(dtype=np.float64)
    fit_miw = _fit_log_log_scaling(e0_arr, df["dx_miw"].to_numpy(dtype=np.float64))
    fit_ref = _fit_log_log_scaling(e0_arr, df["dx_ref_qm"].to_numpy(dtype=np.float64))

    # Criterio honesto de veredicto: IC 95% incluye -0.5 y R^2 >= 0.95
    miw_passed = bool(
        fit_miw["contains_minus_half"]
        and np.isfinite(fit_miw["r_squared"])
        and fit_miw["r_squared"] >= 0.95
    )
    verdict = (
        "MIW-DS reproduce el escalado E0^(-1/2) dentro del IC 95 % en el rango evaluado."
        if miw_passed
        else "MIW-DS NO superó la prueba de escalado de de Broglie (Delta_x ~ E0^(-1/2)) en el rango evaluado."
    )

    # Gráfica log-log y residuos
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].loglog(df["E0"], df["dx_de_broglie"], "k:", lw=2.0, label="Asintótico de Broglie ~ E0^(-1/2)")
    axes[0].loglog(
        df["E0"],
        df["dx_ref_qm"],
        "s--",
        lw=1.5,
        label=f"Ref. QM (pend={fit_ref['slope']:.3f})",
    )
    axes[0].loglog(
        df["E0"],
        df["dx_miw"],
        "o-",
        lw=1.8,
        label=f"MIW-DS N={n_worlds} (pend={fit_miw['slope']:.3f})",
    )
    axes[0].set_xlabel("E0 (adimensional)")
    axes[0].set_ylabel("Separación media de franjas Δx")
    axes[0].set_title("Escalado energético log(Δx) vs log(E0)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, which="both", alpha=0.3)

    if len(fit_miw["residuals_log"]) == len(e0_arr):
        axes[1].axhline(0.0, color="k", ls=":", lw=1.2)
        axes[1].plot(np.log(e0_arr), fit_miw["residuals_log"], "o-", label="Residuos MIW-DS")
        if len(fit_ref["residuals_log"]) == len(e0_arr):
            axes[1].plot(np.log(e0_arr), fit_ref["residuals_log"], "s--", label="Residuos Ref. QM")
    axes[1].set_xlabel("log(E0)")
    axes[1].set_ylabel("Residuo en log(Δx)")
    axes[1].set_title("Residuos del ajuste lineal log-log")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "energy_scaling_fit.png", dpi=150)
    plt.close(fig)

    summary = {
        "units": UNITS_LABEL,
        "params": {
            "N": int(n_worlds),
            "d": float(d),
            "sigma": float(sigma),
            "D": float(detector_distance_D),
            "h_kernel": float(h_kernel),
            "dt": float(dt),
            "E0_range": [float(min(e0_values)), float(max(e0_values))],
            "E0_values": [float(v) for v in e0_values],
        },
        "fit_miw": fit_miw,
        "fit_ref_qm": fit_ref,
        "miw_passed_de_broglie_scaling": miw_passed,
        "verdict": verdict,
        "rows": rows,
    }
    (out_dir / "energy_scaling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_energy_scaling_experiment()
    print("=== RESULTADOS ESCALADO ENERGÉTICO ===")
    print(
        pd.DataFrame(out["rows"])[
            ["E0", "T", "dx_de_broglie", "dx_ref_qm", "dx_miw", "miw_rel_err_vs_de_broglie", "max_energy_drift"]
        ].to_string(index=False)
    )
    print("\nAjuste MIW:", json.dumps(out["fit_miw"], indent=2))
    print("Ajuste Ref QM:", json.dumps(out["fit_ref_qm"], indent=2))
    print("Veredicto:", out["verdict"])
