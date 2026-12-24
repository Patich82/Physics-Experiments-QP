"""Interactive Streamlit + Plotly scientific dashboard (v2) for exp2-meridu-simulator.

Upgrades in v2:
- Dimensionally consistent Bogoliubov dispersion parameterized by alpha_B = hbar / (2 m*)
  and derived healing length xi = sqrt(2) * alpha_B / c_s.
- Explicit KPI separation of comoving-frame |v_g - v_s| / c_s and lab-frame |v_g| / c_s.
- Adaptive KDE (Scott / Silverman) or manual bandwidth control + optional raw histogram overlay.
- Full-width 3-tab layout (eliminating horizontal clipping of SymPy equations) with
  interactive N -> 2N ray convergence audit to rule out KDE discretization artifacts.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from physics.ray_solver import (
    BandwidthSpec,
    FeynmanExperimentResult,
    run_feynman_experiment,
    run_n_convergence_study,
)
from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    coherence_length,
    comoving_group_velocity_ratio,
    compile_fields,
    get_latex_equations,
)

# ---------------------------------------------------------------------------
# Page configuration & scientific dark styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MERIDU 2D v2 | Métrica Análoga & Dispersión de Bogoliubov",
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
        font-size: 0.78rem;
        font-weight: 600;
    }
    .regime-badge-sub {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: rgba(56, 189, 248, 0.18);
        color: #38BDF8;
        border: 1px solid #38BDF8;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _plotly_dark_layout(title: str, xaxis_title: str, yaxis_title: str, height: int = 400) -> dict:
    """Shared dark scientific theme configuration for Plotly figures."""
    return dict(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1020",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=55, r=25, t=48, b=48),
        xaxis=dict(title=xaxis_title, gridcolor="#1E293B", zerolinecolor="#334155"),
        yaxis=dict(title=yaxis_title, gridcolor="#1E293B", zerolinecolor="#334155"),
        legend=dict(bgcolor="rgba(15, 23, 42, 0.85)", bordercolor="#334155", borderwidth=1),
    )


def build_feynman_distribution_figure(
    res: FeynmanExperimentResult,
    z_screen: float,
    show_raw_hist: bool = False,
) -> go.Figure:
    """Plot 1: KDE densities P1, P2, P1+P2, P12 (+ optional raw histogram) and Delta_12(x)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"Patrón en Pantalla z = {z_screen:.1f} (KDE h = {res.kde_bandwidth_used:.3f}) — Conmutación C1, C2, C12",
            "Discrepancia Δ₁₂(x) = P⁽¹²⁾(x) − (P⁽¹⁾(x) + P⁽²⁾(x))",
        ),
    )
    x = res.x_centers

    if show_raw_hist:
        fig.add_trace(
            go.Bar(
                x=x,
                y=res.raw_H12,
                name="Histograma crudo C12",
                marker_color="rgba(16, 185, 129, 0.28)",
                marker_line_color="rgba(16, 185, 129, 0.55)",
                marker_line_width=0.7,
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P1,
            mode="lines",
            name="P⁽¹⁾(x) [Solo Rendija 1]",
            line=dict(color="#38BDF8", width=2.0, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P2,
            mode="lines",
            name="P⁽²⁾(x) [Solo Rendija 2]",
            line=dict(color="#A78BFA", width=2.0, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P1_plus_P2,
            mode="lines",
            name="P⁽¹⁾(x) + P⁽²⁾(x) [Suma Aditiva]",
            line=dict(color="#F59E0B", width=2.2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.P12,
            mode="lines",
            name="P⁽¹²⁾(x) [Ambas Rendijas C12]",
            line=dict(color="#10B981", width=3.0),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=res.delta_12,
            mode="lines",
            name="Δ₁₂(x)",
            line=dict(color="#FB7185", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(251, 113, 133, 0.16)",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_color="#64748B", line_width=1, row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0B1020",
        font=dict(color="#CBD5E1", size=12),
        height=540,
        margin=dict(l=55, r=25, t=48, b=48),
        legend=dict(orientation="h", y=-0.12, bgcolor="rgba(15, 23, 42, 0.85)"),
    )
    fig.update_yaxes(title_text="Densidad P(x)", gridcolor="#1E293B", row=1, col=1)
    fig.update_yaxes(title_text="Δ₁₂(x)", gridcolor="#1E293B", row=2, col=1)
    fig.update_xaxes(title_text="Posición transversal en pantalla x", gridcolor="#1E293B", row=2, col=1)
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

    n_rays = c12.x_traj.shape[0]
    stride = max(1, n_rays // 65)
    indices = np.arange(0, n_rays, stride)

    z_clicked, x_clicked, z_blocked, x_blocked = [], [], [], []
    for idx in indices:
        zt = c12.z_traj[idx]
        xt = c12.x_traj[idx]
        in_view = (zt <= z_screen + 0.15) & (np.abs(xt) <= x_limit + 0.5)
        zt_v, xt_v = zt[in_view], xt[in_view]
        if zt_v.size == 0:
            continue
        if c12.clicked_mask[idx]:
            z_clicked.extend(zt_v.tolist() + [None])
            x_clicked.extend(xt_v.tolist() + [None])
        else:
            z_blocked.extend(zt_v.tolist() + [None])
            x_blocked.extend(xt_v.tolist() + [None])

    if z_blocked:
        fig.add_trace(
            go.Scatter(
                x=z_blocked,
                y=x_blocked,
                mode="lines",
                name="Rayos bloqueados / bajo umbral",
                line=dict(color="rgba(148, 163, 184, 0.35)", width=1.0),
                hoverinfo="skip",
            )
        )
    if z_clicked:
        fig.add_trace(
            go.Scatter(
                x=z_clicked,
                y=x_clicked,
                mode="lines",
                name="Rayos detectados (clic en z = D)",
                line=dict(color="#38BDF8", width=1.6),
                hoverinfo="skip",
            )
        )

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
            height=450,
        )
    )
    fig.update_yaxes(range=[-x_limit, x_limit])
    fig.update_xaxes(range=[z0, z_screen + 0.25])
    return fig


def build_uv_dispersion_figure(k0: float, c0: float, alpha_B: float) -> go.Figure:
    """Plot 3: Comoving Bogoliubov group velocity |v_g'| / c_s vs k with parabolic asymptote."""
    xi_0 = float(coherence_length(alpha_B, c0))
    k_xi = 1.0 / max(xi_0, 1e-6)
    k_max = max(2.2 * k0, 3.0 * k_xi, 5.0)
    k_arr = np.linspace(0.01, k_max, 300)

    vg_ratio_arr = comoving_group_velocity_ratio(k_arr, c0, alpha_B)
    parabolic_asymptote = (2.0 * alpha_B * k_arr) / c0
    vg_k0 = float(comoving_group_velocity_ratio(k0, c0, alpha_B))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k_arr,
            y=vg_ratio_arr,
            mode="lines",
            name="|v_g − v_s| / c_s (Bogoliubov exacto)",
            line=dict(color="#F43F5E", width=2.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=k_arr,
            y=parabolic_asymptote,
            mode="lines",
            name="Asíntota parabólica UV (2α_B k / c_s)",
            line=dict(color="#A78BFA", width=1.8, dash="dot"),
        )
    )
    fig.add_hline(
        y=1.0,
        line_width=1.8,
        line_dash="dash",
        line_color="#38BDF8",
        annotation_text="Límite acústico / Lorentziano (|v_g'|/c_s = 1)",
        annotation_position="bottom right",
        annotation_font_color="#38BDF8",
    )
    fig.add_vline(
        x=k_xi,
        line_width=1.4,
        line_dash="dot",
        line_color="#F59E0B",
        annotation_text=f"Cruce ξ⁻¹ = {k_xi:.2f}",
        annotation_position="top right",
        annotation_font_color="#F59E0B",
    )
    fig.add_trace(
        go.Scatter(
            x=[k0],
            y=[vg_k0],
            mode="markers+text",
            name=f"Punto actual k₀ = {k0:.2f} (ξk₀ = {xi_0 * k0:.2f})",
            marker=dict(size=12, color="#10B981", line=dict(color="#FFFFFF", width=2)),
            text=[f"k₀={k0:.2f}, |v_g'|/c_s={vg_k0:.3f}"],
            textposition="top center",
            textfont=dict(color="#10B981", size=12),
        )
    )

    fig.update_layout(
        **_plotly_dark_layout(
            title="Curva de Dispersión de Bogoliubov — Marco Comóvil |v_g − v_s| / c_s vs. k",
            xaxis_title="Número de onda k",
            yaxis_title="Razón comóvil |v_g'| / c_s",
            height=420,
        )
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Physical, Ray-Ensemble & KDE Controls (v2)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚛️ Controles Físicos (v2)")
    st.caption("Métrica Análoga (Volovik) · Bogoliubov Dimensional (α_B) · Umbral PCSFT")

    k0 = st.slider(
        "Momento inicial k₀",
        min_value=0.2,
        max_value=15.0,
        value=2.0,
        step=0.1,
        help="Magnitud del vector de onda inicial de los rayos lanzados desde z₀ = -4.",
    )
    alpha_B = st.slider(
        "Parámetro de dispersión α_B = ħ/(2m*)",
        min_value=0.005,
        max_value=1.000,
        value=float(DEFAULT_PARAMS["alpha_B"]),
        step=0.005,
        format="%.3f",
        help="Parámetro dimensional de Bogoliubov [m²/s]. Determina la longitud de coherencia ξ = √2·α_B/c_s.",
    )
    c_s_val = st.slider(
        "Velocidad de fondo c_s (c₀)",
        min_value=0.5,
        max_value=3.0,
        value=float(DEFAULT_PARAMS["c0"]),
        step=0.1,
    )

    xi_0_live = float(coherence_length(alpha_B, c_s_val))
    xi_k0_live = xi_0_live * float(k0)
    st.info(f"Longitud de coherencia **ξ₀ = {xi_0_live:.4f}** · Parámetro adimensional **ξ₀·k₀ = {xi_k0_live:.3f}**")

    v_s_val = st.slider(
        "Intensidad del flujo v_s",
        min_value=0.0,
        max_value=0.8,
        value=float(DEFAULT_PARAMS["v_z0"]),
        step=0.05,
    )
    d_val = st.slider(
        "Separación de rendijas d",
        min_value=1.2,
        max_value=4.5,
        value=float(DEFAULT_PARAMS["d"]),
        step=0.1,
    )

    omega_ref = float(
        v_s_val * k0 + np.sqrt((c_s_val * k0) ** 2 + (alpha_B**2) * (k0**4))
    )
    e_th_max = max(round(1.5 * omega_ref, 2), 1.0)
    default_e_th = round(0.5 * omega_ref, 2)

    E_th = st.slider(
        "Umbral de detección E_th (PCSFT)",
        min_value=0.0,
        max_value=float(e_th_max),
        value=float(min(default_e_th, e_th_max)),
        step=max(round(e_th_max / 100.0, 3), 0.01),
    )

    st.divider()
    st.subheader("Ensamble y Reconstrucción KDE")
    n_rays = st.slider(
        "Número de rayos N",
        min_value=51,
        max_value=601,
        value=201,
        step=20,
    )
    kde_mode = st.selectbox(
        "Ancho de banda KDE",
        options=["Scott (adaptativo)", "Silverman (adaptativo)", "Manual"],
        index=0,
    )
    if kde_mode == "Manual":
        kde_bandwidth: BandwidthSpec = st.slider(
            "Ancho de banda manual h",
            min_value=0.05,
            max_value=1.00,
            value=0.25,
            step=0.02,
        )
    elif kde_mode.startswith("Scott"):
        kde_bandwidth = "scott"
    else:
        kde_bandwidth = "silverman"

    show_raw_hist = st.toggle("Mostrar histograma crudo", value=False)

    run_clicked = st.button(
        "Ejecutar Simulación 2D (C1, C2, C12)",
        type="primary",
        use_container_width=True,
    )

# Live parameters dictionary
live_params = dict(DEFAULT_PARAMS)
live_params.update(
    {
        "c0": float(c_s_val),
        "v_z0": float(v_s_val),
        "v_x0": float(0.8 * v_s_val),
        "alpha_B": float(alpha_B),
        "d": float(d_val),
        "s1": 1.0,
        "s2": 1.0,
    }
)

Z0_SOURCE = -4.0
Z_SCREEN = 6.0

if "sim_result" not in st.session_state or run_clicked:
    with st.spinner("Integrando ensambles C1, C2 y C12 (RK45 vectorizado)..."):
        sim_result = run_feynman_experiment(
            params=live_params,
            n_rays=int(n_rays),
            k0=float(k0),
            z0=Z0_SOURCE,
            z_screen=Z_SCREEN,
            E_th=float(E_th),
            kde_bandwidth=kde_bandwidth,
        )
    st.session_state["sim_result"] = sim_result
    st.session_state["sim_meta"] = {
        "k0": float(k0),
        "c0": float(c_s_val),
        "alpha_B": float(alpha_B),
        "params": dict(live_params),
        "E_th": float(E_th),
        "n_rays": int(n_rays),
        "kde_bandwidth": kde_bandwidth,
    }

res: FeynmanExperimentResult = st.session_state["sim_result"]
sim_meta = st.session_state["sim_meta"]

# ---------------------------------------------------------------------------
# Header & Top KPI Bar (Explicit Comoving vs Laboratory Frame)
# ---------------------------------------------------------------------------
st.title("MERIDU 2D (v2) — Métrica Análoga y Dispersión de Bogoliubov")
st.caption(
    "Gravedad análoga de Volovik · Dispersión dimensional de Bogoliubov (α_B = ħ/2m*) · "
    "Marco comóvil vs. laboratorio · Control adaptativo KDE y convergencia N → 2N"
)

vg_comoving_now = float(res.vg_comoving_over_cs)
vg_lab_now = float(res.vg_lab_over_cs)
is_superluminal = vg_comoving_now > 1.01
max_divergence = float(np.max(np.abs(res.delta_12)))
max_omega_err = max(r.max_omega_rel_err for r in res.trajectories.values())

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric(
        label="|v_g - v_s| / c_s (Marco Comóvil)",
        value=f"{vg_comoving_now:.4f}",
        delta="Dispersivo UV (ξk₀ > 0)" if is_superluminal else "Límite Acústico / Lorentziano",
        delta_color="inverse" if is_superluminal else "normal",
    )
    badge_html = (
        '<span class="regime-badge-uv">Régimen UV (Bogoliubov)</span>'
        if is_superluminal
        else '<span class="regime-badge-sub">Límite Acústico (|v_g\'| ≈ c_s)</span>'
    )
    st.markdown(badge_html, unsafe_allow_html=True)

with kpi2:
    st.metric(
        label="|v_g| / c_s (Laboratorio)",
        value=f"{vg_lab_now:.4f}",
        delta=f"Arrastre flujo v_z0/c₀ = {sim_meta['params']['v_z0'] / sim_meta['c0']:.2f}",
    )

with kpi3:
    st.metric(
        label="Divergencia max |P₁₂ − (P₁ + P₂)|",
        value=f"{max_divergence:.4f}",
        delta=f"Clics C12: {res.trajectories['C12'].x_hits.size} / {sim_meta['n_rays']}",
    )

with kpi4:
    st.metric(
        label="Error Máximo Conservación ω",
        value=f"{max_omega_err:.2e}",
        delta="Conservado (< 1e-4)" if max_omega_err < 1e-4 else "Revisar tolerancia",
        delta_color="normal" if max_omega_err < 1e-4 else "inverse",
    )

st.divider()

# ---------------------------------------------------------------------------
# Full-Width 3-Tab Layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "1. Simulación 2D y Patrones (P₁, P₂, P₁₂)",
        "2. Ecuaciones Vivas (SymPy)",
        "3. Ruptura UV y Convergencia (N → 2N)",
    ]
)

with tab1:
    fig_feynman = build_feynman_distribution_figure(
        res, z_screen=Z_SCREEN, show_raw_hist=show_raw_hist
    )
    st.plotly_chart(fig_feynman, use_container_width=True)

    fig_rays = build_ray_metric_map_figure(
        res,
        params=sim_meta["params"],
        z0=Z0_SOURCE,
        z_screen=Z_SCREEN,
    )
    st.plotly_chart(fig_rays, use_container_width=True)

with tab2:
    st.subheader("Ecuaciones Simbólicas Compactas (SymPy en vivo)")
    st.caption(
        "Forma compacta en función de c_s(x, z) y v_s(x, z) sin expandir las exponenciales "
        "dentro de la raíz cuadrada (ancho completo sin recorte horizontal)."
    )

    latex_eqs = get_latex_equations(live_params)

    st.markdown("**1. Dispersión dimensional de Bogoliubov y longitud de coherencia**")
    st.latex(latex_eqs["dispersion"])
    st.latex(latex_eqs["coherence"])

    st.markdown("**2. Ecuaciones de Hamilton en forma compacta**")
    st.latex(latex_eqs["dx_dt"])
    st.latex(latex_eqs["dz_dt"])
    st.latex(latex_eqs["dkx_dt"])
    st.latex(latex_eqs["dkz_dt"])

    st.markdown("**3. Definiciones de la barrera $C^\\infty$, velocidad acústica y flujo superfluidico**")
    st.latex(latex_eqs["wall_barrier"])
    st.latex(latex_eqs["c_s"])
    st.latex(latex_eqs["v_sx"])
    st.latex(latex_eqs["v_sz"])

    st.markdown("**4. Parámetros activos sustituidos**")
    st.latex(latex_eqs["params"])

with tab3:
    st.subheader("Curva de Ruptura UV en Marco Comóvil y Auditoría de Convergencia (N → 2N)")

    fig_uv = build_uv_dispersion_figure(
        k0=float(k0),
        c0=float(c_s_val),
        alpha_B=float(alpha_B),
    )
    st.plotly_chart(fig_uv, use_container_width=True)

    st.divider()
    st.markdown("#### Prueba de Convergencia en Número de Rayos ($N \\to 2N$) — Descarte de Artefactos KDE")
    st.write(
        f"Compara la densidad $P^{{(12)}}(x)$ con **$N = {n_rays}$** rayos frente a "
        f"**$2N - 1 = {2 * n_rays - 1}$** rayos bajo el mismo ancho de banda KDE (`{kde_mode}`) "
        "para verificar que las estructuras observadas no sean artefactos de discretización finita."
    )

    if st.button("Ejecutar Prueba de Convergencia (N → 2N)", type="primary"):
        with st.spinner(f"Integrando C12 con N={n_rays} y 2N-1={2 * n_rays - 1} rayos..."):
            conv = run_n_convergence_study(
                params=live_params,
                n_rays=int(n_rays),
                k0=float(k0),
                z0=Z0_SOURCE,
                z_screen=Z_SCREEN,
                E_th=float(E_th),
                kde_bandwidth=kde_bandwidth,
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Error absoluto L₂", f"{conv.l2_error:.5f}")
        c2.metric("Error relativo L₂", f"{100.0 * conv.relative_l2_error:.2f}%")
        c3.metric("Diferencia máxima |ΔP|", f"{conv.max_abs_diff:.5f}")

        fig_conv = go.Figure()
        fig_conv.add_trace(
            go.Scatter(
                x=conv.x_centers,
                y=conv.P12_coarse,
                mode="lines",
                name=f"P⁽¹²⁾ (N = {conv.n_coarse} rayos)",
                line=dict(color="#F59E0B", width=2.2, dash="dash"),
            )
        )
        fig_conv.add_trace(
            go.Scatter(
                x=conv.x_centers,
                y=conv.P12_fine,
                mode="lines",
                name=f"P⁽¹²⁾ (2N = {conv.n_fine} rayos)",
                line=dict(color="#10B981", width=2.8),
            )
        )
        fig_conv.update_layout(
            **_plotly_dark_layout(
                title=f"Convergencia KDE en N (h = {conv.bandwidth_used:.3f}) — Error rel. L₂ = {100.0 * conv.relative_l2_error:.2f}%",
                xaxis_title="Posición transversal x",
                yaxis_title="Densidad P⁽¹²⁾(x)",
                height=380,
            )
        )
        st.plotly_chart(fig_conv, use_container_width=True)
    else:
        st.info("Presiona **Ejecutar Prueba de Convergencia (N → 2N)** para calcular la norma $L_2$.")
