"""Interfaz científica interactiva en Streamlit para el simulador MIW-DS.

Implementación computacional del modelo Many Interacting Worlds (Hall, Deckert y Wiseman,
Phys. Rev. X 4, 041013, 2014) aplicada a la doble rendija 1D con inicialización determinista.

Reglas de diseño:
- Unidades adimensionales declaradas: hbar = 1, m = 1.
- Rutas 100 % relativas basadas en pathlib.Path(__file__).resolve().parent (portable Linux/Cloud).
- La dinámica MIW no importa ni utiliza ninguna función de onda.
- La mecánica cuántica (physics.reference_qm) se utiliza únicamente como referencia externa.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics.density import (
    classical_additive_density,
    interference_discrepancy,
    reconstruct_density_kde,
)
from physics.initial_conditions import initialize_worlds_deterministic
from physics.integrators import integrate_velocity_verlet, recommended_dt_for_n
from physics.metrics import evaluate_double_slit_metrics
from physics.miw_hamiltonian import (
    DEFAULT_HBAR,
    DEFAULT_MASS,
    UNITS_LABEL,
    NumericalInstabilityError,
    WorldCrossingError,
)
from physics.reference_qm import double_slit_density, single_gaussian_density
from physics.symbolic_engine import MIWSymbolicEngine

st.set_page_config(
    page_title="MIW-DS | Visualizador Gráfico y Matemático",
    layout="wide",
)

# Estilos de alto contraste para tema oscuro (tarjetas KPI y pestañas)
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] {
        color: #CBD5E1 !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
    }
    [data-testid="stMetricDelta"] {
        color: #94A3B8 !important;
    }
    [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #30363D;
    }
    [data-baseweb="tab"] {
        background-color: #161B22;
        color: #CBD5E1 !important;
        border: 1px solid #30363D;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        font-weight: 500;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background-color: #1F2937 !important;
        color: #38BDF8 !important;
        border-color: #38BDF8 !important;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_dark_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 420,
    xaxis_range: Optional[Sequence[float]] = None,
    xaxis_type: Optional[str] = None,
    yaxis_type: Optional[str] = None,
) -> go.Figure:
    """Aplica plantilla oscura de alto contraste y tipografía legible (#E2E8F0) a Plotly."""
    axis_common = dict(
        color="#E2E8F0",
        title_font=dict(color="#E2E8F0", size=13),
        tickfont=dict(color="#E2E8F0", size=11),
        gridcolor="rgba(148, 163, 184, 0.22)",
        zerolinecolor="rgba(148, 163, 184, 0.40)",
    )
    xaxis_cfg: Dict[str, Any] = dict(title=xaxis_title, **axis_common)
    yaxis_cfg: Dict[str, Any] = dict(title=yaxis_title, **axis_common)
    if xaxis_range is not None:
        xaxis_cfg["range"] = list(xaxis_range)
    if xaxis_type is not None:
        xaxis_cfg["type"] = xaxis_type
    if yaxis_type is not None:
        yaxis_cfg["type"] = yaxis_type

    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color="#F8FAFC", size=15)),
        font=dict(color="#E2E8F0", size=12),
        paper_bgcolor="#0E1117",
        plot_bgcolor="#161B22",
        xaxis=xaxis_cfg,
        yaxis=yaxis_cfg,
        legend=dict(
            font=dict(color="#E2E8F0", size=11),
            bgcolor="rgba(14, 17, 23, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
        height=height,
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


st.title("MIW-DS — Aplicación Gráfica y Matemática de Many Interacting Worlds")
st.caption(
    "Experimento 5 · Implementación computacional reproducible del modelo MIW 1D de orden bajo "
    "(Hall, Deckert y Wiseman, Phys. Rev. X 4, 041013, 2014) en unidades adimensionales "
    f"({UNITS_LABEL})."
)

# Advertencias científicas obligatorias siempre visibles
st.warning(
    "**Advertencias científicas obligatorias:**  \n"
    "- **Modelo no relativista.**  \n"
    "- **La densidad suavizada no es una función de onda.**  \n"
    "- **Determinismo ontológico no elimina la estadística epistémica.**  \n"
    "- **La concordancia con un caso no demuestra equivalencia cuántica general.**  \n"
    "- **Este simulador no evalúa velocidades superlumínicas.**"
)


@st.cache_data(show_spinner=False)
def _run_cached_simulation(
    n_worlds: int,
    d_val: float,
    sigma_val: float,
    t_final: float,
    dt_val: float,
    h_kernel: float,
) -> Dict[str, Any]:
    """Ejecuta C=1, 2 y 12 deterministamente y devuelve trayectorias, densidades y métricas."""
    n_steps_est = max(1, int(round(t_final / dt_val)))
    save_every = max(1, n_steps_est // 180)
    runs = {}
    for cfg in ("1", "2", "12"):
        x0, p0 = initialize_worlds_deterministic(
            n_worlds=n_worlds, config=cfg, d=d_val, sigma=sigma_val
        )
        runs[cfg] = integrate_velocity_verlet(
            x0,
            p0,
            t_final=t_final,
            dt=dt_val,
            hbar=DEFAULT_HBAR,
            m=DEFAULT_MASS,
            save_every=save_every,
        )

    x_span = max(12.0, 0.5 * d_val + 4.0 * max(sigma_val, t_final / (2.0 * sigma_val)))
    x_grid = np.linspace(-x_span, x_span, 1801)
    rho_1 = reconstruct_density_kde(x_grid, runs["1"].x_traj[-1], h=h_kernel)
    rho_2 = reconstruct_density_kde(x_grid, runs["2"].x_traj[-1], h=h_kernel)
    rho_12 = reconstruct_density_kde(x_grid, runs["12"].x_traj[-1], h=h_kernel)
    rho_ad = classical_additive_density(rho_1, rho_2)
    delta_12 = interference_discrepancy(rho_12, rho_1, rho_2)

    # Referencia cuántica externa (aislada del motor MIW)
    rho_ref_12 = double_slit_density(x_grid, t=t_final, d=d_val, sigma=sigma_val)
    rho_ref_1 = single_gaussian_density(x_grid, t=t_final, mu=-0.5 * d_val, sigma=sigma_val)
    rho_ref_2 = single_gaussian_density(x_grid, t=t_final, mu=+0.5 * d_val, sigma=sigma_val)

    metrics = evaluate_double_slit_metrics(
        x_grid=x_grid,
        rho_12=rho_12,
        rho_1=rho_1,
        rho_2=rho_2,
        rho_ref=rho_ref_12,
        fringe_region=(-5.0, 5.0),
    )

    return {
        "runs": runs,
        "x_grid": x_grid,
        "rho_1": rho_1,
        "rho_2": rho_2,
        "rho_12": rho_12,
        "rho_ad": rho_ad,
        "delta_12": delta_12,
        "rho_ref_12": rho_ref_12,
        "rho_ref_1": rho_ref_1,
        "rho_ref_2": rho_ref_2,
        "metrics": metrics,
        "params": {
            "N": n_worlds,
            "d": d_val,
            "sigma": sigma_val,
            "T": t_final,
            "dt": dt_val,
            "h": h_kernel,
        },
    }


# Barra lateral de parámetros
st.sidebar.header("Parámetros de simulación")
st.sidebar.info(f"Unidades activas: **{UNITS_LABEL}**")

n_worlds = st.sidebar.slider("Número de mundos N", min_value=11, max_value=161, value=41, step=10)
d_val = st.sidebar.number_input("Separación entre rendijas d", min_value=1.0, max_value=12.0, value=5.0, step=0.5)
sigma_val = st.sidebar.number_input("Anchura inicial de rendija σ", min_value=0.2, max_value=2.0, value=0.5, step=0.05)
t_final = st.sidebar.number_input("Tiempo de evolución T", min_value=0.1, max_value=10.0, value=2.5, step=0.25)

dt_rec = recommended_dt_for_n(n_worlds, sigma=sigma_val)
st.sidebar.caption(f"Paso temporal estable recomendado para N={n_worlds}: Δt ≈ {dt_rec:.2e}")
dt_val = st.sidebar.number_input(
    "Paso temporal Δt",
    min_value=1e-6,
    max_value=0.05,
    value=float(dt_rec),
    format="%.6f",
)
h_kernel = st.sidebar.number_input("Ancho de kernel gaussiano h", min_value=0.05, max_value=1.5, value=0.25, step=0.05)
config_sel = st.sidebar.selectbox(
    "Configuración a inspeccionar (C)",
    options=["12", "1", "2"],
    index=0,
    help="Se ejecutan C=1, C=2 y C=12 para calcular la referencia clásica aditiva y A(N).",
)

run_button = st.sidebar.button("Ejecutar simulación", type="primary", width="stretch")

# Motor simbólico (fuente única de verdad para LaTeX)
sym_engine = MIWSymbolicEngine()
eqs_latex = sym_engine.get_general_latex_equations()

# Inicialización automática con N=41 en la primera carga para visualización inmediata
if "sim_state" not in st.session_state:
    try:
        st.session_state["sim_state"] = _run_cached_simulation(
            n_worlds=41,
            d_val=5.0,
            sigma_val=0.5,
            t_final=2.5,
            dt_val=float(recommended_dt_for_n(41, sigma=0.5)),
            h_kernel=0.25,
        )
        st.session_state["sim_error"] = None
    except (WorldCrossingError, NumericalInstabilityError) as exc:
        st.session_state["sim_state"] = None
        st.session_state["sim_error"] = str(exc)

if run_button:
    n_steps_est = max(1, int(round(t_final / dt_val)))
    with st.spinner(f"Integrando C=1, 2, 12 con Velocity Verlet (N={n_worlds}, ~{n_steps_est} pasos)..."):
        try:
            st.session_state["sim_state"] = _run_cached_simulation(
                n_worlds=n_worlds,
                d_val=d_val,
                sigma_val=sigma_val,
                t_final=t_final,
                dt_val=dt_val,
                h_kernel=h_kernel,
            )
            st.session_state["sim_error"] = None
        except (WorldCrossingError, NumericalInstabilityError) as exc:
            st.session_state["sim_state"] = None
            st.session_state["sim_error"] = str(exc)

# Panel de estado científico
st.subheader("Panel de estado científico")
if st.session_state.get("sim_error"):
    st.error(f"Simulación detenida por inestabilidad numérica explícita: {st.session_state['sim_error']}")

sim = st.session_state["sim_state"]
if sim is not None:
    run_sel = sim["runs"][config_sel]
    m_ds = sim["metrics"]
    p_run = sim["params"]

    st.markdown(
        f"**Estado:** `Resultado preliminar no validado` — "
        f"Corrida activa: `N={p_run['N']}, d={p_run['d']}, σ={p_run['sigma']}, "
        f"T={p_run['T']}, Δt={p_run['dt']:.2e}, h={p_run['h']}`"
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Error E₁ (MIW vs QM)", f"{m_ds['E1']:.4f}")
    c2.metric("Error de aditividad A(N)", f"{m_ds['A']:.4f}")
    c3.metric(
        "Visibilidad V ([-5, 5])",
        f"{m_ds['miw_fringes']['visibility']:.3f}"
        if np.isfinite(m_ds["miw_fringes"]["visibility"])
        else "N/A",
        delta=f"QM: {m_ds['ref_fringes']['visibility']:.3f}",
        delta_color="off",
    )
    c4.metric(
        f"Deriva máx. H_N (C={config_sel})",
        f"{run_sel.max_energy_drift:.2e}",
        delta=f"rel: {run_sel.max_rel_energy_drift:.2e}",
        delta_color="off",
    )
    c5.metric(f"Separación mín. (C={config_sel})", f"{run_sel.min_separation_overall:.4e}")

    warnings_list = []
    if p_run["N"] < 161:
        warnings_list.append(
            f"N = {p_run['N']} es moderado/pequeño; el estudio de convergencia muestra que E₁(N) "
            "sigue disminuyendo de forma apreciable hasta N = 321."
        )
    if run_sel.max_rel_energy_drift > 1e-3:
        warnings_list.append(
            f"Deriva relativa de energía elevada ({run_sel.max_rel_energy_drift:.2e}); reduzca Δt."
        )
    if run_sel.status != "ok":
        warnings_list.append(f"Estado de la corrida: {run_sel.status} ({run_sel.status_message}).")
    if warnings_list:
        st.info("**Notas de convergencia:** " + " | ".join(warnings_list))

# Pestañas principales de visualización gráfica y matemática
tab_ds, tab_traj, tab_math, tab_bench = st.tabs(
    [
        "1. Doble Rendija (Densidades y Franjas)",
        "2. Trayectorias, Energía y Separación",
        "3. Formalismo Matemático (SymPy en vivo)",
        "4. Estudios Guardados (Fases 2, 3 y 4)",
    ]
)

with tab_ds:
    if sim is None:
        st.info("Ajuste los parámetros y presione **Ejecutar simulación**.")
    else:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_ad = go.Figure()
            fig_ad.add_trace(
                go.Scatter(x=sim["x_grid"], y=sim["rho_1"], name="P⁽¹⁾ MIW", line=dict(color="#94A3B8", dash="dash"))
            )
            fig_ad.add_trace(
                go.Scatter(x=sim["x_grid"], y=sim["rho_2"], name="P⁽²⁾ MIW", line=dict(color="#FBBF24", dash="dash"))
            )
            fig_ad.add_trace(
                go.Scatter(
                    x=sim["x_grid"],
                    y=sim["rho_ad"],
                    name="P_ad = 0.5(P⁽¹⁾ + P⁽²⁾)",
                    line=dict(color="#F8FAFC", dash="dot", width=2.2),
                )
            )
            fig_ad.add_trace(
                go.Scatter(
                    x=sim["x_grid"],
                    y=sim["rho_12"],
                    name=f"P⁽¹²⁾ MIW (N={p_run['N']})",
                    line=dict(color="#38BDF8", width=2.6),
                )
            )
            _apply_dark_layout(
                fig_ad,
                title="Densidades P₁, P₂, P₁₂ y referencia clásica aditiva",
                xaxis_title="x (adimensional)",
                yaxis_title="Densidad KDE",
                xaxis_range=[-10, 10],
                height=420,
            )
            st.plotly_chart(fig_ad, width="stretch")

        with col_g2:
            fig_qm = go.Figure()
            fig_qm.add_trace(
                go.Scatter(
                    x=sim["x_grid"],
                    y=sim["rho_12"],
                    name=f"P⁽¹²⁾ MIW (N={p_run['N']}, h={p_run['h']})",
                    line=dict(color="#38BDF8", width=2.6),
                )
            )
            fig_qm.add_trace(
                go.Scatter(
                    x=sim["x_grid"],
                    y=sim["rho_ref_12"],
                    name="Referencia cuántica externa |ψ₁₂|²",
                    line=dict(color="#FB7185", width=2.2),
                )
            )
            mx_x = m_ds["miw_fringes"]["maxima_x"]
            mx_y = m_ds["miw_fringes"]["maxima_y"]
            if mx_x:
                fig_qm.add_trace(
                    go.Scatter(
                        x=mx_x,
                        y=mx_y,
                        mode="markers",
                        name="Máximos MIW en [-5, 5]",
                        marker=dict(color="#FDE047", size=9, symbol="triangle-up"),
                    )
                )
            _apply_dark_layout(
                fig_qm,
                title=f"MIW vs Referencia Cuántica Externa (E₁ = {m_ds['E1']:.4f})",
                xaxis_title="x (adimensional)",
                yaxis_title="Densidad",
                xaxis_range=[-10, 10],
                height=420,
            )
            st.plotly_chart(fig_qm, width="stretch")

        fig_delta = go.Figure()
        fig_delta.add_hline(y=0.0, line_dash="dot", line_color="#94A3B8")
        fig_delta.add_trace(
            go.Scatter(
                x=sim["x_grid"],
                y=sim["delta_12"],
                name="Δ₁₂(x, T) = P⁽¹²⁾ - P_ad",
                fill="tozeroy",
                fillcolor="rgba(167, 139, 250, 0.25)",
                line=dict(color="#A78BFA", width=2.2),
            )
        )
        _apply_dark_layout(
            fig_delta,
            title=f"Discrepancia frente a aditividad clásica Δ₁₂(x, T) — A(N) = {m_ds['A']:.4f}",
            xaxis_title="x (adimensional)",
            yaxis_title="Δ₁₂(x, T)",
            xaxis_range=[-10, 10],
            height=300,
        )
        st.plotly_chart(fig_delta, width="stretch")

with tab_traj:
    if sim is None:
        st.info("Ajuste los parámetros y presione **Ejecutar simulación**.")
    else:
        run_sel = sim["runs"][config_sel]
        t_idx = st.slider(
            "Instante de tiempo t para inspeccionar el perfil de mundos",
            min_value=0,
            max_value=int(run_sel.t.size - 1),
            value=int(run_sel.t.size - 1),
        )
        t_curr = float(run_sel.t[t_idx])

        col_t1, col_t2 = st.columns([3, 2])
        with col_t1:
            fig_traj = go.Figure()
            n_w = run_sel.x_traj.shape[1]
            stride = max(1, n_w // 65)
            for j in range(0, n_w, stride):
                fig_traj.add_trace(
                    go.Scatter(
                        x=run_sel.t,
                        y=run_sel.x_traj[:, j],
                        mode="lines",
                        line=dict(width=1.1, color="rgba(56, 189, 248, 0.65)"),
                        showlegend=False,
                    )
                )
            fig_traj.add_vline(x=t_curr, line_dash="dash", line_color="#FB7185", line_width=2)
            _apply_dark_layout(
                fig_traj,
                title=f"Trayectorias deterministas MIW xₙ(t) — Configuración C = {config_sel}",
                xaxis_title="t (adimensional)",
                yaxis_title="xₙ(t)",
                height=440,
            )
            st.plotly_chart(fig_traj, width="stretch")

        with col_t2:
            rho_inst = reconstruct_density_kde(sim["x_grid"], run_sel.x_traj[t_idx], h=p_run["h"])
            fig_snap = go.Figure()
            fig_snap.add_trace(
                go.Scatter(
                    x=sim["x_grid"],
                    y=rho_inst,
                    name=f"MIW KDE en t={t_curr:.2f}",
                    line=dict(color="#38BDF8", width=2.4),
                )
            )
            if config_sel == "12":
                ref_inst = double_slit_density(sim["x_grid"], t=t_curr, d=p_run["d"], sigma=p_run["sigma"])
            elif config_sel == "1":
                ref_inst = single_gaussian_density(sim["x_grid"], t=t_curr, mu=-0.5 * p_run["d"], sigma=p_run["sigma"])
            else:
                ref_inst = single_gaussian_density(sim["x_grid"], t=t_curr, mu=+0.5 * p_run["d"], sigma=p_run["sigma"])
            fig_snap.add_trace(
                go.Scatter(
                    x=sim["x_grid"],
                    y=ref_inst,
                    name=f"Ref. QM en t={t_curr:.2f}",
                    line=dict(color="#FB7185", dash="dash", width=2.0),
                )
            )
            _apply_dark_layout(
                fig_snap,
                title=f"Corte instantáneo en t = {t_curr:.3f}",
                xaxis_title="x (adimensional)",
                yaxis_title="Densidad",
                xaxis_range=[-10, 10],
                height=440,
            )
            st.plotly_chart(fig_snap, width="stretch")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            fig_en = go.Figure()
            fig_en.add_trace(
                go.Scatter(
                    x=run_sel.t,
                    y=run_sel.energy - run_sel.energy_initial,
                    name="H_N(t) - H_N(0)",
                    line=dict(color="#34D399", width=2.0),
                )
            )
            _apply_dark_layout(
                fig_en,
                title=f"Deriva de energía H_N(t) - H_N(0) (C={config_sel})",
                xaxis_title="t (adimensional)",
                yaxis_title="ΔH_N(t)",
                height=360,
            )
            st.plotly_chart(fig_en, width="stretch")

        with col_e2:
            fig_sep = go.Figure()
            fig_sep.add_trace(
                go.Scatter(
                    x=run_sel.t,
                    y=run_sel.min_sep,
                    name="min_n (x_{n+1} - x_n)",
                    line=dict(color="#FBBF24", width=2.0),
                )
            )
            _apply_dark_layout(
                fig_sep,
                title=f"Separación mínima entre mundos (C={config_sel})",
                xaxis_title="t (adimensional)",
                yaxis_title="min Δx(t)",
                height=360,
            )
            st.plotly_chart(fig_sep, width="stretch")

with tab_math:
    st.markdown("### Formalismo Hamiltoniano MIW (generado simbólicamente con SymPy)")
    col_eq1, col_eq2 = st.columns(2)
    with col_eq1:
        st.markdown("**1. Hamiltoniano total $H_N(X, P)$**")
        st.latex(eqs_latex["hamiltonian"])
        st.markdown("**2. Separaciones recíprocas sin infinitos**")
        st.latex(eqs_latex["reciprocal_separations"])
        st.markdown("**3. Potencial inter-mundos de orden bajo $U_N(X)$**")
        st.latex(eqs_latex["interworld_potential"])
    with col_eq2:
        st.markdown("**4. Ecuaciones de movimiento de Hamilton**")
        st.latex(eqs_latex["hamilton_eom"])
        st.markdown("**5. Densidades iniciales y cuantiles deterministas**")
        st.latex(eqs_latex["initial_densities"])
        st.latex(eqs_latex["initial_quantiles"])
        st.markdown("**6. Estimador KDE (herramienta numérica, no función de onda)**")
        st.latex(eqs_latex["kde_density"])

    st.divider()
    st.markdown("### Parámetros sustituidos en la simulación actual")
    st.latex(
        sym_engine.get_substituted_parameters_latex(
            n_worlds=n_worlds,
            d_val=d_val,
            sigma_val=sigma_val,
            t_final=t_final,
            dt=dt_val,
            h_kernel=h_kernel,
            hbar=DEFAULT_HBAR,
            m=DEFAULT_MASS,
        )
    )

    st.divider()
    st.markdown("### Derivación simbólica exacta para $N$ pequeño (SymPy en vivo)")
    n_sym_sel = st.radio("Seleccione N para ver las expresiones analíticas exactas:", [2, 3], horizontal=True)
    small_eqs = sym_engine.get_small_n_latex(n_worlds=n_sym_sel)
    st.latex(small_eqs["U_N"])
    for k in range(1, n_sym_sel + 1):
        st.latex(small_eqs[f"F_{k}"])

with tab_bench:
    st.markdown("### Resultados científicos reproducibles guardados en `outputs/`")

    # Fase 3: Convergencia
    conv_csv = ROOT / "outputs" / "convergence" / "convergence_by_N.csv"
    sens_csv = ROOT / "outputs" / "convergence" / "sensitivity_dt_h.csv"
    if conv_csv.exists():
        df_conv = pd.read_csv(conv_csv)
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_conv = go.Figure()
            fig_conv.add_trace(
                go.Scatter(
                    x=df_conv["N"],
                    y=df_conv["E1"],
                    mode="lines+markers",
                    name="E₁(N) vs Ref. QM",
                    line=dict(color="#38BDF8", width=2.4),
                )
            )
            fig_conv.add_trace(
                go.Scatter(
                    x=df_conv["N"],
                    y=df_conv["A"],
                    mode="lines+markers",
                    name="A(N) error de aditividad",
                    line=dict(color="#FBBF24", dash="dash", width=2.0),
                )
            )
            if sim is not None:
                fig_conv.add_trace(
                    go.Scatter(
                        x=[sim["params"]["N"]],
                        y=[sim["metrics"]["E1"]],
                        mode="markers",
                        marker=dict(size=13, color="#FB7185", symbol="star"),
                        name="Corrida actual E₁",
                    )
                )
            _apply_dark_layout(
                fig_conv,
                title="Fase 3: Convergencia E₁(N) y A(N) (d=5, σ=0.5, T=2.5, h=0.25)",
                xaxis_title="N (número de mundos)",
                yaxis_title="Distancia L1",
                height=380,
            )
            st.plotly_chart(fig_conv, width="stretch")

        with col_c2:
            if sens_csv.exists():
                df_sens = pd.read_csv(sens_csv)
                df_fine = df_sens[(df_sens["dt_level"] == "fine") & (df_sens["status"] == "ok")]
                fig_h = go.Figure()
                h_colors = {"0.1500": "#34D399", "0.2500": "#38BDF8", "0.4000": "#A78BFA"}
                for h_lbl in ["0.1500", "0.2500", "0.4000"]:
                    sub = df_fine[df_fine["h_label"] == h_lbl]
                    if not sub.empty:
                        fig_h.add_trace(
                            go.Scatter(
                                x=sub["N"],
                                y=sub["E1"],
                                mode="lines+markers",
                                name=f"h = {h_lbl}",
                                line=dict(color=h_colors[h_lbl], width=2.2),
                            )
                        )
                _apply_dark_layout(
                    fig_h,
                    title="Fase 3: Sensibilidad de E₁(N) respecto al ancho de kernel h",
                    xaxis_title="N (número de mundos)",
                    yaxis_title="E₁(N)",
                    height=380,
                )
                st.plotly_chart(fig_h, width="stretch")

        st.dataframe(df_conv, width="stretch", hide_index=True)

    st.divider()
    col_b1, col_b2 = st.columns(2)

    # Fase 2: Estado fundamental del oscilador armónico
    gs_csv = ROOT / "outputs" / "ground_state" / "ground_state_results.csv"
    with col_b1:
        if gs_csv.exists():
            df_gs = pd.read_csv(gs_csv)
            fig_gs = go.Figure()
            fig_gs.add_trace(
                go.Scatter(
                    x=df_gs["N"],
                    y=df_gs["H_per_world"],
                    mode="lines+markers",
                    name="MIW numérico H_{N,min}/N",
                    line=dict(color="#38BDF8", width=2.4),
                )
            )
            fig_gs.add_trace(
                go.Scatter(
                    x=df_gs["N"],
                    y=df_gs["E_toy"],
                    mode="lines+markers",
                    name="Fórmula (1 - 1/N)ħω/2",
                    line=dict(color="#34D399", dash="dash", width=2.0),
                )
            )
            fig_gs.add_hline(
                y=0.5,
                line_dash="dot",
                line_color="#F8FAFC",
                annotation_text="ħω/2 = 0.5",
                annotation_font_color="#F8FAFC",
            )
            _apply_dark_layout(
                fig_gs,
                title="Fase 2: Estado fundamental del oscilador armónico",
                xaxis_title="N",
                yaxis_title="Energía media por mundo",
                height=380,
            )
            st.plotly_chart(fig_gs, width="stretch")

    # Fase 4: Escalado energético
    es_json = ROOT / "outputs" / "energy_scaling" / "energy_scaling_summary.json"
    with col_b2:
        if es_json.exists():
            es_data = json.loads(es_json.read_text(encoding="utf-8"))
            df_es = pd.DataFrame(es_data["rows"])
            fig_es = go.Figure()
            fig_es.add_trace(
                go.Scatter(
                    x=df_es["E0"],
                    y=df_es["dx_de_broglie"],
                    mode="lines",
                    name="Asintótico de Broglie ~ E₀^(-1/2)",
                    line=dict(color="#F8FAFC", dash="dot", width=2.0),
                )
            )
            fig_es.add_trace(
                go.Scatter(
                    x=df_es["E0"],
                    y=df_es["dx_ref_qm"],
                    mode="lines+markers",
                    name=f"Ref. QM (pend={es_data['fit_ref_qm']['slope']:.3f})",
                    line=dict(color="#FB7185", dash="dash", width=2.0),
                )
            )
            fig_es.add_trace(
                go.Scatter(
                    x=df_es["E0"],
                    y=df_es["dx_miw"],
                    mode="lines+markers",
                    name=f"MIW-DS N=81 (pend={es_data['fit_miw']['slope']:.3f})",
                    line=dict(color="#38BDF8", width=2.4),
                )
            )
            _apply_dark_layout(
                fig_es,
                title="Fase 4: Escalado energético log(Δx) vs log(E₀)",
                xaxis_title="E₀ (escala log)",
                yaxis_title="Δx (escala log)",
                xaxis_type="log",
                yaxis_type="log",
                height=380,
            )
            st.plotly_chart(fig_es, width="stretch")
            st.caption(f"**Veredicto Fase 4:** {es_data['verdict']}")
