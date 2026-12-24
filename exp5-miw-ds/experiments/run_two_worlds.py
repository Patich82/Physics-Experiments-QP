"""Experimento de verificación analítica para dos mundos libres (N = 2).

Compara Velocity Verlet y solve_ivp contra la solución analítica exacta:
    q(t) = sqrt(q0^2 + (hbar * t / (m * q0))^2).

Guarda resultados en outputs/two_worlds/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from physics.integrators import integrate_solve_ivp, integrate_velocity_verlet
from physics.metrics import two_world_analytical_separation


def run_two_worlds_experiment(
    q0: float = 0.8,
    t_final: float = 4.0,
    dts: list[float] | None = None,
    output_dir: Path | None = None,
) -> dict:
    if dts is None:
        dts = [0.02, 0.01, 0.005, 0.002, 0.001]
    out_dir = output_dir or (ROOT / "outputs" / "two_worlds")
    out_dir.mkdir(parents=True, exist_ok=True)

    x0 = np.array([-0.5 * q0, +0.5 * q0], dtype=np.float64)
    p0 = np.array([0.0, 0.0], dtype=np.float64)

    rows = []
    best_res = None
    for dt in dts:
        res = integrate_velocity_verlet(x0, p0, t_final=t_final, dt=dt, hbar=1.0, m=1.0)
        q_num = res.x_traj[:, 1] - res.x_traj[:, 0]
        q_exact = two_world_analytical_separation(res.t, q0=q0, hbar=1.0, m=1.0)
        max_q_err = float(np.max(np.abs(q_num - q_exact)))
        rows.append(
            {
                "dt": dt,
                "max_q_error": max_q_err,
                "max_energy_drift": res.max_energy_drift,
                "max_rel_energy_drift": res.max_rel_energy_drift,
                "runtime_s": res.runtime_s,
            }
        )
        best_res = res

    t_eval = np.linspace(0.0, t_final, 201)
    res_ivp = integrate_solve_ivp(x0, p0, t_final=t_final, t_eval=t_eval, hbar=1.0, m=1.0)
    q_ivp = res_ivp.x_traj[:, 1] - res_ivp.x_traj[:, 0]
    q_ivp_exact = two_world_analytical_separation(res_ivp.t, q0=q0, hbar=1.0, m=1.0)
    ivp_max_err = float(np.max(np.abs(q_ivp - q_ivp_exact)))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "two_worlds_dt_sweep.csv", index=False)

    # Figura comparativa
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    q_v = best_res.x_traj[:, 1] - best_res.x_traj[:, 0]
    q_ex = two_world_analytical_separation(best_res.t, q0=q0, hbar=1.0, m=1.0)
    axes[0].plot(best_res.t, q_ex, "k-", lw=2.0, label="Analítica q(t)")
    axes[0].plot(best_res.t[::20], q_v[::20], "ro", ms=3.5, label=f"Verlet (dt={dts[-1]})")
    axes[0].plot(res_ivp.t[::10], q_ivp[::10], "b+", ms=5.0, label="solve_ivp (DOP853)")
    axes[0].set_xlabel("t (adimensional)")
    axes[0].set_ylabel("q(t) = x2(t) - x1(t)")
    axes[0].set_title("Dos mundos libres: separación relativa")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].loglog(df["dt"], df["max_q_error"], "o-", label="Error máx. en q(t)")
    axes[1].loglog(df["dt"], df["max_energy_drift"], "s-", label="Deriva máx. H_2")
    axes[1].set_xlabel("dt")
    axes[1].set_ylabel("Error absoluto")
    axes[1].set_title("Convergencia temporal (orden 2)")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "two_worlds_verification.png", dpi=150)
    plt.close(fig)

    summary = {
        "units": "dimensionless (hbar = 1, m = 1)",
        "q0": q0,
        "t_final": t_final,
        "dt_sweep": rows,
        "solve_ivp_max_q_error": ivp_max_err,
        "solve_ivp_max_energy_drift": res_ivp.max_energy_drift,
    }
    (out_dir / "two_worlds_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_two_worlds_experiment()
    print(json.dumps(res, indent=2))
