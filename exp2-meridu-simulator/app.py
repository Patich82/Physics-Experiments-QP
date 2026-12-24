"""Interactive Streamlit + Plotly scientific dashboard for exp2-meridu-simulator.

Connects directly to physics.symbolic_engine (Single Source of Truth) and
physics.ray_solver (vectorized RK45 Hamiltonian ray integrator) to explore
Volovik analogue gravity, Bogoliubov UV Lorentz-breaking dispersion, and
Feynman double-slit switching (C1, C2, C12) with PCSFT energy-threshold detection.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from physics.ray_solver import FeynmanExperimentResult, run_feynman_experiment
from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    compile_fields,
    get_latex_equations,
    group_velocity_ratio,
)

# ---------------------------------------------------------------------------
# Page configuration & scientific dark styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MERIDU 2D | Métrica Análoga & Umbral",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1020;
        color: #E2E8F0;
    }
    div[data-testid="stMetric"] {
        background-color: #131B2E;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 12px 16px;
    }
    .regime-badge-uv {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: rgba(244, 63, 94, 0.18);
        color: #FB7185;
        border: 1px solid #FB7185;
        font-size: 0.80rem;
        font-weight: 600;
    }
    .regime-badge-sub {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: rgba(56, 189, 248, 0.18);
        color: #38BDF8;
        border: 1px solid #38BDF8;
        font-size: 0.80rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _plotly_dark_layout(title: str, xaxis_title: str, yaxis_title: str, height: int = 380) -> dict:
    """Shared dark scientific theme configuration for Plotly figures."""
    return dict(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1020",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=55, r=25, t=48, b=48),
        xaxis=dict(
            title=xaxis_title,
            gridcolor="#1E293B",
            zerolinecolor="#334155",
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor="#1E293B",
            zerolinecolor="#334155",
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#334155",
            borderwidth=1,
        ),
    )


def build_feynman_distribution_figure(res: FeynmanExperimentResult, z_screen: float) -> go.Figure:
    """Plot 1: Feynman panels (b) & (c) — P1(x), P2(x), P1+P2, and P12(x) at z = D."""
    fig = go.Figure()
    x = res.x_centers

    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P1,
            mode="lines",
            name="P₁(x) [Solo Rendija 1]",
            line=dict(color="#38BDF8", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P2,
            mode="lines",
            name="P₂(x) [Solo Rendija 2]",
            line=dict(color="#A78BFA", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P1_plus_P2,
            mode="lines",
            name="P₁(x) + P₂(x) [Suma Clásica]",
            line=dict(color="#F59E0B", width=2.2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P12,
            mode="lines",
            name="P₁₂(x) [Ambas Rendijas C12]",
            line=dict(color="#10B981", width=3),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.14)",
        )
    )

    fig.update_layout(
        **_plotly_dark_layout(
            title=f"Patrón en Pantalla z = {z_screen:.1f} — Conmutación de Feynman (C1, C2, C12)",
            xaxis_title="Posición transversal en pantalla x",
            yaxis_title="Densidad de probabilidad P(x)",
            height=380,
        )
    )
    return fig


def build_ray_metric_map_figure(
    res: FeynmanExperimentResult,
    params: dict,
    z0: float,
    z_screen: float,
    x_limit: float = 5.0,
) -> go.Figure:
    """Plot 2: 2D heatmap of c_s(x, z) with deterministic C12 ray trajectories overlaid."""
    c12 = res.trajectories["C12"]
    c12_params = dict(params, s1=1.0, s2=1.0)
    fields_fn = compile_fields(c12_params)

    z_grid = np.linspace(z0, z_screen, 160)
    x_grid = np.linspace(-x_limit, x_limit, 160)
    Z_mesh, X_mesh = np.meshgrid(z_grid, x_grid)
    _, cs_mesh, _, _ = fields_fn(X_mesh, Z_mesh)

    fig = go.Figure()

    # Heatmap of local characteristic speed c_s(x, z)
    fig.add_trace(
        go.Heatmap(
            x=z_grid,
            y=x_grid,
            z=cs_mesh,
            colorscale="Inferno",
            colorbar=dict(
                title=dict(text="c_s(x, z)", font=dict(color="#E2E8F0")),
                tickfont=dict(color="#CBD5E1"),
            ),
            opacity=0.88,
            name="c_s(x, z)",
            hovertemplate="z=%{x:.2f}<br>x=%{y:.2f}<br>c_s=%{z:.3f}<extra></extra>",
        )
    )

    # Subsample rays for smooth interactive rendering while preserving clicked trajectories
    n_rays = c12.x_traj.shape[0]
    max_display = 65
    stride = max(1, n_rays // max_display)
    indices = np.arange(0, n_rays, stride)

    # Combine clicked rays into a single NaN-separated trace for crisp GPU performance
    z_clicked_segments = []
    x_clicked_segments = []
    z_blocked_segments = []
    x_blocked_segments = []

    for idx in indices:
        zt = c12.z_traj[idx]
        xt = c12.x_traj[idx]
        # Clip display at z_screen for clarity
        in_view = (zt <= z_screen + 0.15) & (np.abs(xt) <= x_limit + 0.5)
        zt_v = zt[in_view]
        xt_v = xt[in_view]
        if zt_v.size == 0:
            continue
        if c12.clicked_mask[idx]:
            z_clicked_segments.extend(zt_v.tolist() + [None])
            x_clicked_segments.extend(xt_v.tolist() + [None])
        else:
            z_blocked_segments.extend(zt_v.tolist() + [None])
            x_blocked_segments.extend(xt_v.tolist() + [None])

    if z_blocked_segments:
        fig.add_trace(
            go.Scatter(
                x=z_blocked_segments,
                y=x_blocked_segments,
                mode="lines",
                name="Rayos bloqueados / bajo umbral",
                line=dict(color="rgba(148, 163, 184, 0.35)", width=1.0),
                hoverinfo="skip",
            )
        )

    if z_clicked_segments:
        fig.add_trace(
            go.Scatter(
                x=z_clicked_segments,
                y=x_clicked_segments,
                mode="lines",
                name="Rayos detectados (clic en z = D)",
                line=dict(color="#38BDF8", width=1.6),
                hoverinfo="skip",
            )
        )

    # Wall plane (z = 0) and detector screen (z = D) markers
    fig.add_vline(
        x=0.0,
        line_width=1.5,
        line_dash="dash",
        line_color="#F8FAFC",
        annotation_text="Pared z=0",
        annotation_position="top left",
        annotation_font_color="#F8FAFC",
    )
    fig.add_vline(
        x=z_screen,
        line_width=2.0,
        line_dash="solid",
        line_color="#10B981",
        annotation_text=f"Pantalla z={z_screen:.1f}",
        annotation_position="top left",
        annotation_font_color="#10B981",
    )

    fig.update_layout(
        **_plotly_dark_layout(
            title="Mapa 2D de Métrica Acústica c_s(x, z) y Trayectorias Deterministas (C12)",
            xaxis_title="Coordenada longitudinal z",
            yaxis_title="Coordenada transversal x",
            height=420,
        )
    )
    fig.update_yaxes(range=[-x_limit, x_limit])
    fig.update_xaxes(range=[z0, z_screen + 0.25])
    return fig


def build_uv_dispersion_figure(k0: float, c0: float, Lambda: float) -> go.Figure:
    """Plot 3: UV Lorentz-breaking curve v_g(k) / c_s vs k with operating point k0 and barrier = 1."""
    k_crit = Lambda * c0
    k_max = max(2.2 * k0, 2.5 * k_crit, 5.0)
    k_arr = np.linspace(0.01, k_max, 300)
    vg_ratio_arr = group_velocity_ratio(k_arr, c0, Lambda)
    vg_k0 = float(group_velocity_ratio(k0, c0, Lambda))

    fig = go.Figure()

    # Dispersion curve
    fig.add_trace(
        go.Scatter(
            x=k_arr,
            y=vg_ratio_arr,
            mode="lines",
            name="v_g(k) / c_s (Bogoliubov UV)",
            line=dict(color="#F43F5E", width=2.8),
        )
    )

    # Lorentz barrier line v_g / c_s = 1
    fig.add_hline(
        y=1.0,
        line_width=1.8,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text="Barrera Lorentziana (v_g / c_s = 1)",
        annotation_position="bottom right",
        annotation_font_color="#38BDF8",
    )

    # Characteristic UV crossover scale k = Lambda * c_s
    fig.add_vline(
        x=k_crit,
        line_width=1.4,
        line_dash="dot",
        line_color="#F59E0B",
        annotation_text=f"Escala UV Λ·c_s = {k_crit:.2f}",
        annotation_position="top right",
        annotation_font_color="#F59E0B",
    )

    # Current operating point k0
    fig.add_trace(
        go.Scatter(
            x=[k0],
            y=[vg_k0],
            mode="markers+text",
            name=f"Punto actual k₀ = {k0:.2f}",
            marker=dict(size=12, color="#10B981", line=dict(color="#FFFFFF", width=2)),
            text=[f"k₀={k0:.2f}, v_g/c_s={vg_k0:.3f}"],
            textposition="top center",
            textfont=dict(color="#10B981", size=12),
        )
    )

    fig.update_layout(
        **_plotly_dark_layout(
            title="Curva de Ruptura UV — Velocidad de Grupo Efectiva v_g(k) / c_s",
            xaxis_title="Número de onda k",
            yaxis_title="Razón v_g(k) / c_s",
            height=360,
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Physical Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚛️ Controles Físicos")
    st.caption("Experimento 2: Métrica Análoga (Volovik) + Dispersión Bogoliubov + Umbral PCSFT")

    k0 = st.slider(
        "Momento inicial k₀",
        min_value=0.2,
        max_value=15.0,
        value=2.0,
        step=0.1,
        help="Magnitud del vector de onda inicial de los rayos lanzados desde z₀ = -4.",
    )
    Lambda = st.slider(
        "Escala UV Λ (cruce a v_g > c_s)",
        min_value=0.5,
        max_value=50.0,
        value=10.0,
        step=0.5,
        help="Escala de ruptura de Lorentz efectiva; para k > Λ·c_s domina el régimen superlumínico UV.",
    )
    c_s_val = st.slider(
        "Velocidad de fondo c_s",
        min_value=0.5,
        max_value=3.0,
        value=float(DEFAULT_PARAMS["c0"]),
        step=0.1,
        help="Velocidad característica acústica asintótica c₀ lejos de la pared.",
    )
    v_s_val = st.slider(
        "Intensidad del flujo v_s",
        min_value=0.0,
        max_value=0.8,
        value=float(DEFAULT_PARAMS["v_z0"]),
        step=0.05,
        help="Intensidad del flujo superfluidico de fondo v_s(x, z).",
    )
    d_val = st.slider(
        "Separación de rendijas d",
        min_value=1.2,
        max_value=4.5,
        value=float(DEFAULT_PARAMS["d"]),
        step=0.1,
        help="Distancia centro a centro entre las rendijas en x = ±d/2.",
    )

    # Estimate reference omega(k0) so E_th slider has a physically meaningful range
    omega_ref = float(
        v_s_val * k0 + np.sqrt((c_s_val * k0) ** 2 + (k0**4) / (Lambda**2))
    )
    e_th_max = max(round(1.5 * omega_ref, 2), 1.0)
    default_e_th = round(0.5 * omega_ref, 2)

    E_th = st.slider(
        "Umbral de detección E_th (PCSFT)",
        min_value=0.0,
        max_value=float(e_th_max),
        value=float(min(default_e_th, e_th_max)),
        step=max(round(e_th_max / 100.0, 3), 0.01),
        help="Solo registran clic en z = D los rayos cuya energía local ω supere E_th.",
    )

    n_rays = st.slider(
        "Número de rayos N",
        min_value=51,
        max_value=401,
        value=201,
        step=10,
        help="Tamaño del ensamble determinista integrado vectorialmente con RK45.",
    )

    run_clicked = st.button(
        "Ejecutar Simulación 2D (C1, C2, C12)",
        type="primary",
        use_container_width=True,
    )

# Build live parameter dictionary synchronized with sliders
live_params = dict(DEFAULT_PARAMS)
live_params.update(
    {
        "c0": float(c_s_val),
        "v_z0": float(v_s_val),
        "v_x0": float(0.8 * v_s_val),
        "Lambda": float(Lambda),
        "d": float(d_val),
        "s1": 1.0,
        "s2": 1.0,
    }
)

Z0_SOURCE = -4.0
Z_SCREEN = 6.0

# Run initial simulation automatically or when button is clicked
if "sim_result" not in st.session_state or run_clicked:
    with st.spinner("Integrando ensambles C1, C2 y C12 (RK45 vectorizado)..."):
        sim_result = run_feynman_experiment(
            params=live_params,
            n_rays=int(n_rays),
            k0=float(k0),
            z0=Z0_SOURCE,
            z_screen=Z_SCREEN,
            E_th=float(E_th),
        )
    st.session_state["sim_result"] = sim_result
    st.session_state["sim_meta"] = {
        "k0": float(k0),
        "c0": float(c_s_val),
        "Lambda": float(Lambda),
        "params": dict(live_params),
        "E_th": float(E_th),
        "n_rays": int(n_rays),
    }

res: FeynmanExperimentResult = st.session_state["sim_result"]
sim_meta = st.session_state["sim_meta"]

# ---------------------------------------------------------------------------
# Header & Top KPI Bar
# ---------------------------------------------------------------------------
st.title("MERIDU 2D — Simulador de Métrica Análoga, Dispersión UV y Umbral")
st.caption(
    "Gravedad análoga de Volovik · Dispersión de Bogoliubov (término UV k⁴/Λ²) · "
    "Doble rendija de Feynman (C1, C2, C12) con detección por umbral PCSFT"
)

vg_ratio_now = float(res.vg_over_cs)
is_superluminal = vg_ratio_now > 1.01
max_divergence = float(np.max(np.abs(res.P12 - res.P1_plus_P2)))
max_omega_err = max(r.max_omega_rel_err for r in res.trajectories.values())

kpi_col1, kpi_col2, kpi_col3 = st.columns(3)

with kpi_col1:
    st.metric(
        label="Velocidad de Grupo Efectiva (v_g / c_s)",
        value=f"{vg_ratio_now:.4f}",
        delta="Superlumínico UV (v_g > c_s)" if is_superluminal else "Sublumínico / Lorentziano",
        delta_color="inverse" if is_superluminal else "normal",
    )
    badge_html = (
        '<span class="regime-badge-uv">Régimen Superlumínico UV</span>'
        if is_superluminal
        else '<span class="regime-badge-sub">Régimen Sublumínico / Lorentziano</span>'
    )
    st.markdown(badge_html, unsafe_allow_html=True)

with kpi_col2:
    st.metric(
        label="Divergencia Máxima max |P₁₂ - (P₁ + P₂)|",
        value=f"{max_divergence:.4f}",
        delta=f"Clics C12: {res.trajectories['C12'].x_hits.size} / {sim_meta['n_rays']}",
    )

with kpi_col3:
    st.metric(
        label="Error Máximo de Conservación de ω",
        value=f"{max_omega_err:.2e}",
        delta="Conservado (< 1e-4)" if max_omega_err < 1e-4 else "Revisar tolerancia",
        delta_color="normal" if max_omega_err < 1e-4 else "inverse",
    )

st.divider()

# ---------------------------------------------------------------------------
# Main Two-Column Layout: Left = Live Equations, Right = 3 Interactive Plots
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.05, 1.95], gap="large")

with left_col:
    st.subheader("Ecuaciones Vivas (SymPy)")
    st.caption("Derivadas simbólicamente en tiempo real desde `physics/symbolic_engine.py`.")

    latex_eqs = get_latex_equations(live_params)

    with st.expander("Parámetros actuales en vivo", expanded=True):
        st.latex(latex_eqs["params"])

    st.markdown("**1. Dispersión de Bogoliubov con ruptura UV**")
    st.latex(latex_eqs["dispersion"])

    st.markdown("**2. Métrica análoga y barrera $C^\\infty$**")
    st.latex(latex_eqs["wall_barrier"])
    st.latex(latex_eqs["c_s"])
    st.latex(latex_eqs["v_sx"])
    st.latex(latex_eqs["v_sz"])

    st.markdown("**3. Ecuaciones de Hamilton de rayos deterministas**")
    with st.expander("Velocidades de grupo (ẋ, ż)", expanded=True):
        st.latex(latex_eqs["dx_dt"])
        st.latex(latex_eqs["dz_dt"])

    with st.expander("Fuerzas refractivas / métricas (k̇_x, k̇_z)", expanded=False):
        st.latex(latex_eqs["dkx_dt"])
        st.latex(latex_eqs["dkz_dt"])

with right_col:
    st.subheader("Resultados Interactivos (Plotly)")

    fig_feynman = build_feynman_distribution_figure(res, z_screen=Z_SCREEN)
    st.plotly_chart(fig_feynman, use_container_width=True)

    fig_rays = build_ray_metric_map_figure(
        res=res,
        params=sim_meta["params"],
        z0=Z0_SOURCE,
        z_screen=Z_SCREEN,
    )
    st.plotly_chart(fig_rays, use_container_width=True)

    fig_uv = build_uv_dispersion_figure(
        k0=float(k0),
        c0=float(c_s_val),
        Lambda=float(Lambda),
    )
    st.plotly_chart(fig_uv, use_container_width=True)
