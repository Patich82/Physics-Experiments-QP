"""
exp3-cai-ds: Experimento 3 — Autómata Celular Determinista aplicado a la
Doble Rendija de Feynman (Interpretación de Autómata Celular de Gerard 't Hooft).

Interfaz científica interactiva en Streamlit + Plotly (4 pestañas):
  1. Doble Rendija (P^(1), P^(2), P^(12), P_ad, |psi_12|^2 externa, Delta_12)
  2. Evolución Ontológica en la Red 2D (t in [0, T])
  3. Formalismo Matemático (SymPy en vivo + sustitución de parámetros activos)
  4. Auditoría de Escalado y Convergencia (resolución + escala Delta x ~ E_0^{-1/2})
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from physics.ca_engine import (
    DIR_POS_Z,
    InitMode,
    LatticeConfig,
    ReversibleDoubleSlitCA,
    SimulationRunResult,
    SlitConfig,
)
from physics.metrics import (
    DoubleSlitMetrics,
    analyze_double_slit_experiment,
    compare_resolution_convergence,
    compute_visibility,
)
from physics.symbolic_engine import (
    generate_lattice_rules_latex,
    generate_minimal_blocks_report,
)

# ---------------------------------------------------------------------------
# Page configuration & scientific dark theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="exp3-cai-ds | Autómata Celular Determinista (Doble Rendija)",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }
    .kpi-card {
        background: linear-gradient(145deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F8FAFC;
        font-family: "JetBrains Mono", "Consolas", monospace;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #38BDF8;
        margin-top: 3px;
    }
    .badge-ok {
        color: #34D399;
        font-weight: 700;
    }
    .badge-warn {
        color: #FBBF24;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0B1120",
    plot_bgcolor="#111827",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
    margin=dict(l=55, r=25, t=48, b=48),
)


# ---------------------------------------------------------------------------
# Cached deterministic simulation & verification helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_cached_experiment(
    nx: int,
    nz: int,
    slit_sep: int,
    slit_width: int,
    clock_period: int,
    max_transverse_quota: int,
    wavelength_lat: float,
    mode: InitMode,
    correlation_eta: float,
    steps: int,
) -> Tuple[LatticeConfig, Dict[SlitConfig, SimulationRunResult], DoubleSlitMetrics, bool, int]:
    """Run C1, C2, C12 deterministically and verify exact bijection on a short probe."""
    z_src = max(4, nz // 4)
    z_wall = z_src + max(2, nz // 16)
    z_det = min(nz - 4, z_wall + max(10, (nz * 3) // 8))

    cfg = LatticeConfig(
        nx=nx,
        nz=nz,
        z_src=z_src,
        z_wall=z_wall,
        z_det=z_det,
        slit_sep=slit_sep,
        slit_width=slit_width,
        clock_period=clock_period,
        max_transverse_quota=max_transverse_quota,
        wavelength_lat=wavelength_lat,
    )
    ca = ReversibleDoubleSlitCA(cfg)
    runs = ca.run_all_configurations(mode=mode, correlation_eta=correlation_eta, steps=steps)
    metrics = analyze_double_slit_experiment(runs)

    # Exact bit-for-bit reversibility probe on C12 (8 forward + 8 backward steps)
    wall_c12 = ca.build_wall_mask("C12")
    s0 = ca.build_initial_state("C12", mode=mode, correlation_eta=correlation_eta)
    probe = s0.copy()
    probe_steps = min(8, steps)
    for _ in range(probe_steps):
        probe = ca.step_forward(probe, wall_c12)
    for _ in range(probe_steps):
        probe = ca.step_backward(probe, wall_c12)
    rev_err = int(np.max(np.abs(probe - s0)))
    is_reversible = rev_err == 0

    return cfg, runs, metrics, is_reversible, rev_err


@st.cache_data(show_spinner=False)
def compute_2d_ontological_snapshots(
    nx: int,
    nz: int,
    z_src: int,
    z_wall: int,
    z_det: int,
    slit_sep: int,
    slit_width: int,
    clock_period: int,
    max_transverse_quota: int,
    wavelength_lat: float,
    slit_config: SlitConfig,
    mode: InitMode,
    correlation_eta: float,
    steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Record exact discrete occupation density rho(t, x, z) = sum_{d, phi} S(t, x, z, d, phi)
    for every t in [0, steps], plus wall_mask and particle_history.
    """
    cfg = LatticeConfig(
        nx=nx,
        nz=nz,
        z_src=z_src,
        z_wall=z_wall,
        z_det=z_det,
        slit_sep=slit_sep,
        slit_width=slit_width,
        clock_period=clock_period,
        max_transverse_quota=max_transverse_quota,
        wavelength_lat=wavelength_lat,
    )
    ca = ReversibleDoubleSlitCA(cfg)
    wall_mask = ca.build_wall_mask(slit_config)
    state = ca.build_initial_state(slit_config, mode=mode, correlation_eta=correlation_eta)

    snapshots = np.empty((steps + 1, nx, nz), dtype=np.int64)
    particle_history = np.empty(steps + 1, dtype=np.int64)

    snapshots[0] = state.sum(axis=(2, 3))
    particle_history[0] = int(state.sum())

    for t in range(1, steps + 1):
        state = ca.step_forward(state, wall_mask)
        snapshots[t] = state.sum(axis=(2, 3))
        particle_history[t] = int(state.sum())

    return snapshots, wall_mask, particle_history


@st.cache_data(show_spinner=False)
def get_symbolic_blocks() -> Tuple[Dict, Dict[str, str]]:
    """Cache SymPy exact derivations for N in {2, 3, 4}."""
    return generate_minimal_blocks_report((2, 3, 4)), generate_lattice_rules_latex()


def estimate_fringe_spacing(profile: np.ndarray, central_fraction: float = 0.65) -> Tuple[float, int]:
    """Estimate mean spacing Delta x between adjacent local maxima in the central screen."""
    _, peaks, _ = compute_visibility(profile, central_fraction=central_fraction)
    n = len(profile)
    margin = int(np.floor(0.5 * (1.0 - central_fraction) * n))
    central_peaks = peaks[(peaks >= margin) & (peaks <= n - margin)]
    if len(central_peaks) < 2:
        return float("nan"), int(len(central_peaks))
    diffs = np.diff(central_peaks.astype(np.float64))
    return float(np.mean(diffs)), int(len(central_peaks))


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("⚛️ exp3-cai-ds")
st.sidebar.caption("Autómata Celular Determinista ('t Hooft CAI)")
st.sidebar.divider()

mode_label = st.sidebar.radio(
    "Modo de inicialización (Control de Superdeterminismo)",
    options=[
        "Modo A (Local independiente)",
        "Modo B (Superdeterminista)",
    ],
    index=1,
)
mode: InitMode = "mode_a" if mode_label.startswith("Modo A") else "mode_b"

if mode == "mode_b":
    correlation_eta = st.sidebar.slider(
        "Correlación superdeterminista η",
        min_value=0.0,
        max_value=1.0,
        value=1.0,
        step=0.05,
        help="η = 0 recupera Modo A exactamente; η = 1 acopla al máximo la fase inicial φ₀ con C₁₂.",
    )
else:
    correlation_eta = 0.0
    st.sidebar.info("Modo A activo: estados iniciales estrictamente independientes de C (η = 0).")

slit_choice_label = st.sidebar.selectbox(
    "Configuración activa de rendijas C",
    options=["C12 (Ambas rendijas)", "C1 (Solo rendija 1)", "C2 (Solo rendija 2)"],
    index=0,
)
active_slit: SlitConfig = (
    "C12" if slit_choice_label.startswith("C12") else ("C1" if slit_choice_label.startswith("C1") else "C2")
)

st.sidebar.divider()
st.sidebar.subheader("Geometría y Microestados de Red")

grid_size = st.sidebar.select_slider(
    "Tamaño de red (Nx = Nz)",
    options=[32, 48, 64, 80, 96],
    value=64,
)
nx = nz = int(grid_size)

max_sep = max(6, nx // 2)
slit_sep = st.sidebar.slider(
    "Separación de rendijas d (sitios)",
    min_value=4,
    max_value=max_sep,
    value=min(12, max_sep),
    step=2,
)
max_width = max(2, slit_sep - 2)
slit_width = st.sidebar.slider(
    "Ancho de rendija a (sitios)",
    min_value=2,
    max_value=min(10, max_width),
    value=min(4, max_width),
    step=1,
)

# Microstates M = Q * R where Q = 2*s_max + 1
clock_period = st.sidebar.select_slider(
    "Periodo de reloj discreto R",
    options=[8, 10, 12, 14, 16],
    value=12,
)
s_max_upper = min(7, clock_period - 2)
max_transverse_quota = st.sidebar.slider(
    "Cuota angular máxima s_max (Q = 2·s_max + 1)",
    min_value=2,
    max_value=s_max_upper,
    value=min(5, s_max_upper),
    step=1,
)
n_sectors_q = 2 * max_transverse_quota + 1
n_microstates_m = n_sectors_q * clock_period
st.sidebar.caption(f"Microestados de fase discreta: **M = Q · R = {n_sectors_q} × {clock_period} = {n_microstates_m}**")

wavelength_lat = st.sidebar.slider(
    "Longitud de onda de fase λ_red (sitios)",
    min_value=2.0,
    max_value=12.0,
    value=4.0,
    step=0.5,
)

# Compute recommended T for current grid
_tmp_z_src = max(4, nz // 4)
_tmp_z_wall = _tmp_z_src + max(2, nz // 16)
_tmp_z_det = min(nz - 4, _tmp_z_wall + max(10, (nz * 3) // 8))
_tmp_cfg = LatticeConfig(
    nx=nx,
    nz=nz,
    z_src=_tmp_z_src,
    z_wall=_tmp_z_wall,
    z_det=_tmp_z_det,
    slit_sep=slit_sep,
    slit_width=slit_width,
    clock_period=clock_period,
    max_transverse_quota=max_transverse_quota,
    wavelength_lat=wavelength_lat,
)
default_T = _tmp_cfg.default_steps()
steps_T = st.sidebar.slider(
    "Pasos temporales T",
    min_value=max(10, (_tmp_z_det - _tmp_z_src) + 2),
    max_value=nz - 1,
    value=default_T,
    step=1,
)

# ---------------------------------------------------------------------------
# Run main deterministic simulation
# ---------------------------------------------------------------------------
cfg, runs, metrics, is_reversible, rev_err = run_cached_experiment(
    nx=nx,
    nz=nz,
    slit_sep=slit_sep,
    slit_width=slit_width,
    clock_period=clock_period,
    max_transverse_quota=max_transverse_quota,
    wavelength_lat=wavelength_lat,
    mode=mode,
    correlation_eta=correlation_eta,
    steps=steps_T,
)

# Header
st.title("Experimento 3: Autómata Celular Determinista — Doble Rendija de Feynman")
st.caption(
    f"Red {cfg.nx}×{cfg.nz} · c_red = a/τ = {cfg.c_red:.2f} · "
    f"Fase discreta Z_{cfg.n_phases} (Q={cfg.n_sectors}, R={cfg.clock_period}) · "
    f"Modo: {mode_label} (η={correlation_eta:.2f}) · Configuración activa: {active_slit}"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Doble Rendija (P¹, P², P¹²)",
        "2. Evolución Ontológica 2D",
        "3. Formalismo Matemático (SymPy)",
        "4. Auditoría de Escalado y Convergencia",
    ]
)

# ===========================================================================
# TAB 1: Double-Slit Distributions & KPI Cards
# ===========================================================================
with tab1:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">No-Aditividad max|Δ₁₂|</div>
                <div class="kpi-value">{metrics.max_abs_delta_12:.4e}</div>
                <div class="kpi-sub">L₂(Δ₁₂) = {metrics.l2_delta_12:.4e}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Visibilidad de Franjas V</div>
                <div class="kpi-value">{metrics.visibility:.4f}</div>
                <div class="kpi-sub">Máximos locales detectados: {len(metrics.peak_positions)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Error L₂ vs. Ref. Cuántica</div>
                <div class="kpi-value">{metrics.l2_error_vs_quantum:.4f}</div>
                <div class="kpi-sub">Referencia externa |ψ₁₂(x, T)|²</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        rev_badge = (
            '<span class="badge-ok">EXACTA (err = 0)</span>'
            if is_reversible
            else f'<span class="badge-warn">FALLO (err = {rev_err})</span>'
        )
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Reversibilidad UᵀU = I</div>
                <div class="kpi-value">{rev_badge}</div>
                <div class="kpi-sub">N(T) = N(0) = {runs[active_slit].initial_total_particles:,}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Interactive Plot 1: P^(1), P^(2), P^(12), P_ad, and External Quantum Reference
    p12_unit_scale = float(metrics.p12.sum())
    qm_scaled = metrics.quantum_ref * p12_unit_scale

    fig_main = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"Distribuciones en Pantalla Detectora (z_det = {cfg.z_det}) — Contraste Ontológico vs. Ref. Cuántica Externa",
            "Discrepancia de No-Aditividad Δ₁₂(x) = P⁽¹²⁾(x) − (P⁽¹⁾(x) + P⁽²⁾(x))",
        ),
    )

    fig_main.add_trace(
        go.Scatter(
            x=metrics.x_coords,
            y=metrics.p1,
            name="P⁽¹⁾(x) [CA: Rendija 1]",
            line=dict(color="#60A5FA", width=2.8 if active_slit == "C1" else 1.5, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig_main.add_trace(
        go.Scatter(
            x=metrics.x_coords,
            y=metrics.p2,
            name="P⁽²⁾(x) [CA: Rendija 2]",
            line=dict(color="#A78BFA", width=2.8 if active_slit == "C2" else 1.5, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig_main.add_trace(
        go.Scatter(
            x=metrics.x_coords,
            y=metrics.p_additive,
            name="P_ad(x) = P⁽¹⁾ + P⁽²⁾",
            line=dict(color="#94A3B8", width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig_main.add_trace(
        go.Scatter(
            x=metrics.x_coords,
            y=metrics.p12,
            name="P⁽¹²⁾(x) [CA Ontológico]",
            line=dict(color="#38BDF8", width=3.0 if active_slit == "C12" else 2.0),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        ),
        row=1,
        col=1,
    )
    fig_main.add_trace(
        go.Scatter(
            x=metrics.x_coords,
            y=qm_scaled,
            name="|ψ₁₂(x, T)|² [Ref. Cuántica Externa]",
            line=dict(color="#F472B6", width=2.0, dash="longdash"),
        ),
        row=1,
        col=1,
    )

    if len(metrics.peak_indices) > 0:
        fig_main.add_trace(
            go.Scatter(
                x=metrics.peak_positions,
                y=metrics.p12[metrics.peak_indices],
                mode="markers",
                name="Máximos locales P⁽¹²⁾",
                marker=dict(color="#FBBF24", size=8, symbol="diamond"),
            ),
            row=1,
            col=1,
        )

    # Discrepancy Delta_12(x)
    bar_colors = ["#34D399" if v >= 0 else "#F87171" for v in metrics.delta_12]
    fig_main.add_trace(
        go.Bar(
            x=metrics.x_coords,
            y=metrics.delta_12,
            name="Δ₁₂(x)",
            marker_color=bar_colors,
            opacity=0.85,
        ),
        row=2,
        col=1,
    )
    fig_main.add_hline(y=0.0, line_color="#64748B", line_width=1, row=2, col=1)

    fig_main.update_layout(height=640, legend=dict(orientation="h", y=-0.12), **PLOTLY_LAYOUT)
    fig_main.update_yaxes(title_text="Probabilidad (escala flujo común)", row=1, col=1)
    fig_main.update_yaxes(title_text="Δ₁₂(x)", row=2, col=1)
    fig_main.update_xaxes(title_text="Posición transversal en pantalla x_i (sitios de red)", row=2, col=1)

    st.plotly_chart(fig_main, width="stretch")

    with st.expander("Separación ontológica y diagnóstico de máximos locales"):
        st.write(
            "- **Evolución ontológica (`physics/ca_engine.py`):** Conteos enteros exactos de estados discretos "
            "que cruzan $z_{\\text{det}}$ en el canal $+z$ bajo la permutación local $U(\\tau) = U_{\\text{advect}} \\circ U_{\\text{scatter}}$."
        )
        st.write(
            "- **Referencia cuántica externa (`physics/metrics.py`):** Superposición escalar de Huygens-Fresnel "
            "$|\\psi_{12}(x, T)|^2$ calculada por separado exclusivamente para contraste visual y métrico."
        )
        st.write(f"- **Posiciones de máximos locales en $P^{{(12)}}$:** `{np.round(metrics.peak_positions, 2).tolist()}`")


# ===========================================================================
# TAB 2: 2D Ontological Evolution on the Lattice
# ===========================================================================
with tab2:
    st.subheader(f"Mapa Discreto de Estados Ontológicos en la Red ({cfg.nx}×{cfg.nz}) — Configuración {active_slit}")
    st.caption(
        "Cada celda muestra la ocupación entera exacta ∑_{d,φ} S(t, x_i, z_j, d, φ) evolucionando "
        "por permutación local sin superposición cuántica."
    )

    snapshots, wall_mask, p_hist = compute_2d_ontological_snapshots(
        nx=cfg.nx,
        nz=cfg.nz,
        z_src=cfg.z_src,
        z_wall=cfg.z_wall,
        z_det=cfg.z_det,
        slit_sep=cfg.slit_sep,
        slit_width=cfg.slit_width,
        clock_period=cfg.clock_period,
        max_transverse_quota=cfg.max_transverse_quota,
        wavelength_lat=cfg.wavelength_lat,
        slit_config=active_slit,
        mode=mode,
        correlation_eta=correlation_eta,
        steps=steps_T,
    )

    t_slider = st.slider(
        "Instante discreto t ∈ [0, T]",
        min_value=0,
        max_value=steps_T,
        value=min(steps_T // 2, steps_T),
        step=1,
    )

    c_info1, c_info2, c_info3 = st.columns(3)
    c_info1.metric("Paso temporal t", f"{t_slider} / {steps_T}")
    c_info2.metric("Excitaciones totales N(t)", f"{int(p_hist[t_slider]):,}")
    c_info3.metric("Conservación N(t) − N(0)", f"{int(p_hist[t_slider] - p_hist[0])}")

    frame = snapshots[t_slider].astype(np.float64)
    # Use log1p scale for clean contrast between dense source/reflected wave and transmitted slit beams
    z_display = np.log1p(frame)

    fig_2d = go.Figure()
    fig_2d.add_trace(
        go.Heatmap(
            z=z_display,
            x=np.arange(cfg.nz),
            y=np.arange(cfg.nx),
            colorscale="Cividis",
            colorbar=dict(title="ln(1 + Ocupación)"),
            hovertemplate="z_j=%{x}<br>x_i=%{y}<br>ln(1+N)=%{z:.2f}<extra></extra>",
        )
    )

    # Overlay opaque wall cells explicitly
    wall_xs = np.where(wall_mask[:, cfg.z_wall])[0]
    fig_2d.add_trace(
        go.Scatter(
            x=np.full(len(wall_xs), cfg.z_wall),
            y=wall_xs,
            mode="markers",
            name="Pared opaca W(C)",
            marker=dict(color="#EF4444", size=6, symbol="square"),
        )
    )

    fig_2d.add_vline(x=cfg.z_src, line_dash="dot", line_color="#38BDF8", annotation_text="Fuente z_src")
    fig_2d.add_vline(x=cfg.z_det, line_dash="dash", line_color="#34D399", annotation_text="Pantalla z_det")

    fig_2d.update_layout(
        height=560,
        title=f"Ocupación Ontológica Exacta en t = {t_slider} (Sin superposición; v ≤ c_red = {cfg.c_red:.2f})",
        xaxis_title="Eje de propagación z_j (sitios)",
        yaxis_title="Eje transversal x_i (sitios)",
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_2d, width="stretch")


# ===========================================================================
# TAB 3: Live Symbolic Formalism (SymPy)
# ===========================================================================
with tab3:
    st.subheader("Formalismo Matemático Exacto (SymPy en vivo)")
    blocks, rules_latex = get_symbolic_blocks()

    st.markdown("#### 1. Reglas de Evolución Ontológica, Reversibilidad y Límite Causal")
    st.latex(rules_latex["ontological_evolution"])
    st.latex(rules_latex["effective_hamiltonian_definition"])
    st.latex(rules_latex["causal_speed_limit"])
    st.latex(rules_latex["step_decomposition"])
    st.latex(rules_latex["scatter_free_rule"])
    st.latex(rules_latex["scatter_wall_rule"])
    st.latex(rules_latex["advection_rule"])
    st.latex(rules_latex["superdeterminism_metric"])

    st.divider()
    st.markdown("#### 2. Bloques Mínimos de Permutación $U_N(\\tau)$ y Hamiltoniano Efectivo $H_{\\text{eff}, N}$")
    block_n = st.segmented_control(
        "Dimensión del bloque cíclico mínimo N",
        options=[2, 3, 4],
        default=3,
    )
    if block_n is None:
        block_n = 3
    blk = blocks[int(block_n)]

    col_s1, col_s2, col_s3 = st.columns(3)
    col_s1.success(f"Ortogonal $U^T U = I$: `{blk.is_orthogonal_reversible}`")
    col_s2.success(f"Unitaria $U^\\dagger U = I$: `{blk.is_unitary}`")
    col_s3.success(f"Hermítico $H_{{\\text{{eff}}}}^\\dagger = H_{{\\text{{eff}}}}$: `{blk.is_hermitian}`")

    st.latex(blk.latex_u)
    st.latex(blk.latex_reversibility)
    st.latex(blk.latex_spectrum)
    st.latex(blk.latex_h_eff)

    st.divider()
    st.markdown("#### 3. Parámetros Activos Sustituidos de la Simulación Actual")
    L_screen = cfg.z_det - cfg.z_wall
    k_lat = 2.0 * np.pi / cfg.wavelength_lat
    dx_qm_pred = cfg.wavelength_lat * L_screen / cfg.slit_sep
    st.latex(
        rf"N_x = {cfg.nx},\quad N_z = {cfg.nz},\quad d = {cfg.slit_sep},\quad "
        rf"a_{{\text{{rendija}}}} = {cfg.slit_width},\quad L = z_{{\text{{det}}}} - z_{{\text{{wall}}}} = {L_screen}"
    )
    st.latex(
        rf"T = {steps_T},\quad Q = {cfg.n_sectors},\quad R = {cfg.clock_period},\quad "
        rf"M = Q \cdot R = {cfg.n_phases},\quad c_{{\text{{red}}}} = \frac{{a}}{{\tau}} = {cfg.c_red:.2f}"
    )
    st.latex(
        rf"\lambda_{{\text{{red}}}} = {cfg.wavelength_lat:.2f},\quad "
        rf"k_{{\text{{red}}}} = \frac{{2\pi}}{{\lambda_{{\text{{red}}}}}} = {k_lat:.4f},\quad "
        rf"\eta = {correlation_eta:.2f},\quad "
        rf"\Delta x_{{\text{{ref}}}} = \frac{{\lambda_{{\text{{red}}}} L}}{{d}} = {dx_qm_pred:.2f}\;\text{{sitios}}"
    )


# ===========================================================================
# TAB 4: Scaling & Convergence Audit
# ===========================================================================
with tab4:
    st.subheader("Auditoría de Escalado de Red y Ley de Franjas $\\Delta x \\propto E_0^{-1/2}$")
    st.write(
        "Ejecuta dos barridos numéricos independientes: (A) convergencia en norma $L_2$ al refinar la "
        "resolución $(N_x, N_z)$, y (B) contraste del espaciado de franjas $\\Delta x$ frente al parámetro "
        "de energía/momento discreto $E_0 \\propto k_{\\text{red}}^2 = (2\\pi/\\lambda_{\\text{red}})^2$ "
        "para identificar el régimen donde el autómata reproduce o falla frente a $\\Delta x \\propto E_0^{-1/2}$."
    )

    run_audit_btn = st.button("Ejecutar Auditoría de Escalado y Convergencia", type="primary")

    if run_audit_btn:
        with st.spinner("Ejecutando barrido de resolución (32 → 48 → 64 → 96) y barrido de momento/energía..."):
            # --- A. Resolution Convergence Sweep ---
            base_cfg_32 = LatticeConfig(
                nx=32,
                nz=32,
                z_src=8,
                z_wall=10,
                z_det=22,
                slit_sep=6,
                slit_width=2,
                clock_period=12,
                max_transverse_quota=5,
                wavelength_lat=2.5,
            )
            res_configs = [
                ("32×32", base_cfg_32),
                ("64×64", base_cfg_32.scaled(2)),
                ("96×96", base_cfg_32.scaled(3)),
            ]
            res_profiles: List[Tuple[str, np.ndarray]] = []
            for label, rcfg in res_configs:
                rca = ReversibleDoubleSlitCA(rcfg)
                rruns = rca.run_all_configurations(mode=mode, correlation_eta=correlation_eta)
                rmet = analyze_double_slit_experiment(rruns)
                res_profiles.append((label, rmet.p12))

            finest_label, finest_p = res_profiles[-1]
            conv_rows = []
            for label, prof in res_profiles[:-1]:
                rel_l2 = compare_resolution_convergence(prof, finest_p)
                conv_rows.append((label, len(prof), rel_l2))

            # --- B. Fringe Spacing Delta x vs E_0 = 0.5 * k_lat^2 (Mode B) ---
            # Sweep across UV (aliased/discretized), intermediate (continuum), and IR (screen-limited)
            lambdas = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.5, 11.0])
            sweep_cfg_base = LatticeConfig(
                nx=64,
                nz=64,
                z_src=16,
                z_wall=20,
                z_det=44,
                slit_sep=12,
                slit_width=4,
                clock_period=12,
                max_transverse_quota=5,
            )
            L_sw = float(sweep_cfg_base.z_det - sweep_cfg_base.z_wall)
            d_sw = float(sweep_cfg_base.slit_sep)

            e0_vals: List[float] = []
            inv_sqrt_e0: List[float] = []
            dx_ca_vals: List[float] = []
            dx_qm_vals: List[float] = []
            rel_err_vals: List[float] = []
            regime_labels: List[str] = []

            for lam in lambdas:
                k_val = 2.0 * np.pi / float(lam)
                e0 = 0.5 * (k_val ** 2)  # discrete non-relativistic energy proxy E_0 = k^2 / 2
                dx_theory = float(lam) * L_sw / d_sw

                scfg = LatticeConfig(
                    nx=64,
                    nz=64,
                    z_src=16,
                    z_wall=20,
                    z_det=44,
                    slit_sep=12,
                    slit_width=4,
                    clock_period=12,
                    max_transverse_quota=5,
                    wavelength_lat=float(lam),
                )
                sca = ReversibleDoubleSlitCA(scfg)
                sruns = sca.run_all_configurations(mode="mode_b", correlation_eta=1.0)
                smet = analyze_double_slit_experiment(sruns)
                dx_meas, n_peaks = estimate_fringe_spacing(smet.p12, central_fraction=0.70)

                err_rel = abs(dx_meas - dx_theory) / dx_theory if np.isfinite(dx_meas) else float("nan")
                if not np.isfinite(dx_meas) or n_peaks < 2:
                    regime = "Fallo IR (pocas franjas en pantalla)"
                elif lam <= 2.0 or err_rel > 0.20:
                    regime = "Desviación UV / discretización de red"
                else:
                    regime = "Reproduce Δx ∝ E₀⁻¹/²"

                e0_vals.append(e0)
                inv_sqrt_e0.append(e0 ** (-0.5))
                dx_ca_vals.append(dx_meas)
                dx_qm_vals.append(dx_theory)
                rel_err_vals.append(err_rel)
                regime_labels.append(regime)

        # Render Resolution Convergence Results
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"#### A. Convergencia de Resolución ({mode_label}, ref: {finest_label})")
            fig_res = go.Figure()
            colors = ["#FBBF24", "#38BDF8", "#34D399"]
            for (label, prof), col in zip(res_profiles, colors):
                n_pts = len(prof)
                u = (np.arange(n_pts) + 0.5) / n_pts
                rho = (prof / prof.sum()) * n_pts
                fig_res.add_trace(
                    go.Scatter(x=u, y=rho, name=f"Red {label}", line=dict(color=col, width=2.2))
                )
            fig_res.update_layout(
                height=380,
                xaxis_title="Coordenada normalizada u = x / N_x",
                yaxis_title="Densidad continua ρ(u)",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_res, width="stretch")

            for label, n_pts, rel_l2 in conv_rows:
                st.write(f"- **Red {label} vs. {finest_label}:** error relativo $L_2 = {rel_l2:.4f}$")

        with col_b:
            st.markdown("#### B. Escala $\\Delta x$ vs. $E_0^{-1/2}$ (Modo B, $\\eta=1$)")
            fig_scale = go.Figure()
            fig_scale.add_trace(
                go.Scatter(
                    x=inv_sqrt_e0,
                    y=dx_qm_vals,
                    name="Ley teórica Δx = (λL/d) ∝ E₀⁻¹/²",
                    line=dict(color="#F472B6", width=2.2, dash="dash"),
                )
            )
            fig_scale.add_trace(
                go.Scatter(
                    x=inv_sqrt_e0,
                    y=dx_ca_vals,
                    mode="lines+markers",
                    name="Autómata Celular Δx_CA (Modo B)",
                    line=dict(color="#38BDF8", width=2.5),
                    marker=dict(size=8),
                )
            )
            fig_scale.update_layout(
                height=380,
                xaxis_title="Escala de energía inversa E₀⁻¹/² = √2 / k_red",
                yaxis_title="Espaciado entre franjas Δx (sitios)",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_scale, width="stretch")

        # Explicit diagnostic table showing where CA reproduces or fails
        st.markdown("#### Tabla de Diagnóstico: Reproducción vs. Ruptura de $\\Delta x \\propto E_0^{-1/2}$")
        table_data = {
            "λ_red (sitios)": [round(float(x), 2) for x in lambdas],
            "E₀ = k²/2": [round(x, 3) for x in e0_vals],
            "E₀⁻¹/²": [round(x, 3) for x in inv_sqrt_e0],
            "Δx teórico (λL/d)": [round(x, 2) for x in dx_qm_vals],
            "Δx medido (CA)": [round(x, 2) if np.isfinite(x) else None for x in dx_ca_vals],
            "Error relativo": [f"{100*x:.1f}%" if np.isfinite(x) else "N/A" for x in rel_err_vals],
            "Diagnóstico": regime_labels,
        }
        st.dataframe(table_data, width="stretch", hide_index=True)

        if mode == "mode_a":
            st.warning(
                "Nota: El selector principal está en **Modo A (Local independiente)**, donde el autómata "
                "no genera franjas (Δ₁₂ = 0). El barrido B se evalúa en Modo B (η=1) para auditar la escala "
                "de franjas bajo correlación superdeterminista."
            )
    else:
        st.info("Presiona **Ejecutar Auditoría de Escalado y Convergencia** para correr los barridos numéricos.")
