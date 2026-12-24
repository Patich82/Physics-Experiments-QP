"""Experimento de doble rendija MIW-DS (configuraciones C = 1, 2, 12).

Evoluciona trayectorias MIW deterministas en V(x) = 0 sin función de onda,
reconstruye densidades con kernel gaussiano normalizado y compara contra
la referencia cuántica externa (physics.reference_qm) únicamente en la capa
de métricas/experimentos.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from physics.density import (
    classical_additive_density,
    interference_discrepancy,
    reconstruct_density_kde,
)
from physics.initial_conditions import initialize_worlds_deterministic
from physics.integrators import SimulationResult, integrate_velocity_verlet, recommended_dt_for_n
from physics.metrics import evaluate_double_slit_metrics
from physics.miw_hamiltonian import DEFAULT_HBAR, DEFAULT_MASS, UNITS_LABEL
from physics.reference_qm import double_slit_density, double_slit_overlap


def run_double_slit_case(
    n_worlds: int = 81,
    d: float = 5.0,
    sigma: float = 0.5,
    t_final: float = 2.5,
    dt: Optional[float] = None,
    h_kernel: float = 0.25,
    x_min: float = -12.0,
    x_max: float = 12.0,
    n_grid: int = 2401,
    fringe_region: Tuple[float, float] = (-5.0, 5.0),
    save_every: Optional[int] = None,
    c_limit: Optional[float] = None,
    output_dir: Optional[Path] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Ejecuta C = 1, 2 y 12 para un conjunto fijo de parámetros físicos."""
    if dt is None:
        dt = recommended_dt_for_n(n_worlds, sigma=sigma)

    n_steps_est = max(1, int(round(t_final / dt)))
    if save_every is None:
        save_every = max(1, n_steps_est // 200)

    results: Dict[str, SimulationResult] = {}
    for cfg in ("1", "2", "12"):
        x0, p0 = initialize_worlds_deterministic(n_worlds=n_worlds, config=cfg, d=d, sigma=sigma)
        results[cfg] = integrate_velocity_verlet(
            x0,
            p0,
            t_final=t_final,
            dt=dt,
            hbar=DEFAULT_HBAR,
            m=DEFAULT_MASS,
            v_ext=None,
            f_ext=None,
            save_every=save_every,
            c_limit=c_limit,
            extra_params={"config": cfg, "d": d, "sigma": sigma, "h_kernel": h_kernel},
        )

    x_grid = np.linspace(x_min, x_max, n_grid, dtype=np.float64)
    rho_1 = reconstruct_density_kde(x_grid, results["1"].x_traj[-1], h=h_kernel)
    rho_2 = reconstruct_density_kde(x_grid, results["2"].x_traj[-1], h=h_kernel)
    rho_12 = reconstruct_density_kde(x_grid, results["12"].x_traj[-1], h=h_kernel)
    rho_ad = classical_additive_density(rho_1, rho_2)
    delta_12 = interference_discrepancy(rho_12, rho_1, rho_2)

    # Referencia cuántica externa (aislada del motor MIW)
    rho_ref = double_slit_density(x_grid, t=t_final, d=d, sigma=sigma, hbar=DEFAULT_HBAR, m=DEFAULT_MASS)

    metrics = evaluate_double_slit_metrics(
        x_grid=x_grid,
        rho_12=rho_12,
        rho_1=rho_1,
        rho_2=rho_2,
        rho_ref=rho_ref,
        fringe_region=fringe_region,
        prominence_fraction=0.02,
    )

    payload: Dict[str, Any] = {
        "units": UNITS_LABEL,
        "params": {
            "N": int(n_worlds),
            "d": float(d),
            "sigma": float(sigma),
            "T": float(t_final),
            "dt": float(dt),
            "h_kernel": float(h_kernel),
            "x_grid_bounds": [float(x_min), float(x_max)],
            "n_grid": int(n_grid),
            "fringe_region": [float(fringe_region[0]), float(fringe_region[1])],
            "initial_qm_overlap": double_slit_overlap(d=d, sigma=sigma),
        },
        "runs": {
            cfg: {
                "status": res.status,
                "energy_initial": res.energy_initial,
                "max_energy_drift": res.max_energy_drift,
                "max_rel_energy_drift": res.max_rel_energy_drift,
                "min_separation_overall": res.min_separation_overall,
                "max_speed_overall": res.max_speed_overall,
                "order_violations": res.order_violations,
                "rejected_steps": res.rejected_steps,
                "runtime_s": res.runtime_s,
            }
            for cfg, res in results.items()
        },
        "metrics": metrics,
    }

    if save_artifacts:
        out_dir = output_dir or (ROOT / "outputs" / "double_slit")
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"N{n_worlds}_dt{dt:.1e}_h{h_kernel:.2f}"

        df_dens = pd.DataFrame(
            {
                "x": x_grid,
                "rho_1": rho_1,
                "rho_2": rho_2,
                "rho_12": rho_12,
                "rho_ad": rho_ad,
                "delta_12": delta_12,
                "rho_ref_qm": rho_ref,
            }
        )
        df_dens.to_csv(out_dir / f"densities_{tag}.csv", index=False)
        (out_dir / f"summary_{tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        axes[0].plot(x_grid, rho_1, "--", alpha=0.7, label="P^(1) MIW")
        axes[0].plot(x_grid, rho_2, "--", alpha=0.7, label="P^(2) MIW")
        axes[0].plot(x_grid, rho_ad, "k:", lw=1.8, label="P_ad = 0.5(P1+P2)")
        axes[0].plot(x_grid, rho_12, "b-", lw=1.8, label=f"P^(12) MIW (N={n_worlds})")
        axes[0].plot(x_grid, rho_ref, "r-", lw=1.5, alpha=0.85, label="Ref. cuántica externa")
        axes[0].set_xlim(-10, 10)
        axes[0].set_xlabel("x (adimensional)")
        axes[0].set_ylabel("Densidad")
        axes[0].set_title(f"Doble rendija (E1={metrics['E1']:.3f}, A={metrics['A']:.3f})")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)

        # Trayectorias C=12 (submuestreo visual si N es grande)
        res12 = results["12"]
        stride = max(1, n_worlds // 41)
        for j in range(0, n_worlds, stride):
            axes[1].plot(res12.t, res12.x_traj[:, j], lw=0.7, alpha=0.75)
        axes[1].set_xlabel("t (adimensional)")
        axes[1].set_ylabel("x_n(t)")
        axes[1].set_title(f"Trayectorias MIW C=12 (N={n_worlds})")
        axes[1].grid(True, alpha=0.3)

        # Deriva de energía
        axes[2].plot(res12.t, res12.energy - res12.energy_initial, "b-")
        axes[2].set_xlabel("t (adimensional)")
        axes[2].set_ylabel("H_N(t) - H_N(0)")
        axes[2].set_title(f"Deriva de energía C=12 (máx={res12.max_energy_drift:.2e})")
        axes[2].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / f"double_slit_{tag}.png", dpi=150)
        plt.close(fig)

    payload["_raw"] = {
        "x_grid": x_grid,
        "rho_1": rho_1,
        "rho_2": rho_2,
        "rho_12": rho_12,
        "rho_ad": rho_ad,
        "delta_12": delta_12,
        "rho_ref": rho_ref,
        "results": results,
    }
    return payload


if __name__ == "__main__":
    out = run_double_slit_case(n_worlds=81, d=5.0, sigma=0.5, t_final=2.5, h_kernel=0.25)
    printable = {k: v for k, v in out.items() if k != "_raw"}
    print(json.dumps(printable, indent=2))
