"""
Deterministic, strictly reversible 2D Cellular Automaton (CA) engine for the
Feynman Double-Slit Experiment (exp3-cai-ds), inspired by Gerard 't Hooft's
Cellular Automaton Interpretation (CAI) of Quantum Mechanics.

SCIENTIFIC RIGOR GUARANTEES:
1. ZERO intrinsic probability: No RNG (no `random`, no `np.random`) anywhere.
2. STRICT bijection & reversibility: U(tau) = U_advect o U_scatter is an exact
   permutation of discrete ontological lattice states (U^T U = I, U^{-1} = U^T).
3. STRICT locality & causal speed limit: Every step updates excitations only to
   adjacent von Neumann neighbors (|dx| + |dz| = 1), enforcing v <= c_red = a/tau.
4. STRICT particle conservation: Total lattice occupation sum(S) is invariant for
   every t in [0, T].
5. ONTOLOGICAL SEPARATION: This module contains ONLY the discrete ontological CA
   evolution. No Schrödinger equation or quantum wavefunctions are used to move
   particles.
6. SUPERDETERMINISM CONTROL:
   - Mode A ('mode_a', Local Independent): Initial ontological state at z_src is
     strictly independent of slit configuration C in {C1, C2, C12}.
   - Mode B ('mode_b', Superdeterministic Phase Correlation): Initial discrete
     phase microstates phi_0 in Z_M at z_src are deterministically correlated
     with the global barrier configuration C with tunable strength eta in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np

SlitConfig = Literal["C1", "C2", "C12"]
InitMode = Literal["mode_a", "mode_b"]

# Cardinal velocity channels (von Neumann nearest neighbors, |dx| + |dz| = 1):
# 0: +z (forward), 1: -z (backward), 2: +x (up), 3: -x (down)
DIR_POS_Z = 0
DIR_NEG_Z = 1
DIR_POS_X = 2
DIR_NEG_X = 3
NUM_DIRS = 4


@dataclass(frozen=True)
class LatticeConfig:
    """Configuration for the 2D deterministic reversible cellular automaton."""

    nx: int = 64
    nz: int = 64
    z_src: int = 16
    z_wall: int = 20
    z_det: int = 44
    slit_sep: int = 12
    slit_width: int = 4
    clock_period: int = 12  # R: discrete phase clock period
    max_transverse_quota: int = 5  # s_max < R: gives Q = 2*s_max + 1 sectors
    wavelength_lat: float = 4.0  # discrete lattice phase wavelength (for Mode B correlation)
    base_weight: int = 100  # integer ontological multiplicity scale
    a_spacing: float = 1.0  # lattice spacing a
    tau_step: float = 1.0  # discrete time step tau

    def __post_init__(self) -> None:
        if self.nx < 16 or self.nz < 16:
            raise ValueError("Grid dimensions nx, nz must be >= 16.")
        if not (0 < self.z_src < self.z_wall < self.z_det < self.nz):
            raise ValueError("Require 0 < z_src < z_wall < z_det < nz.")
        if self.clock_period < 4:
            raise ValueError("clock_period (R) must be >= 4.")
        if not (1 <= self.max_transverse_quota <= self.clock_period - 2):
            raise ValueError("max_transverse_quota must satisfy 1 <= s_max <= R - 2.")
        if self.slit_width < 1:
            raise ValueError("slit_width must be >= 1.")

    @property
    def c_red(self) -> float:
        """Maximum causal lattice speed c_red = a / tau."""
        return self.a_spacing / self.tau_step

    @property
    def n_sectors(self) -> int:
        """Number of discrete angular sectors Q = 2 * s_max + 1."""
        return 2 * self.max_transverse_quota + 1

    @property
    def n_phases(self) -> int:
        """Total size M = Q * R of the discrete phase space Z_M."""
        return self.n_sectors * self.clock_period

    @property
    def sector_quotas(self) -> np.ndarray:
        """Signed transverse step quotas s_q in [-s_max, ..., +s_max]."""
        return np.arange(-self.max_transverse_quota, self.max_transverse_quota + 1, dtype=np.int32)

    @property
    def slit_centers(self) -> Tuple[float, float]:
        """Transverse center coordinates (x_slit1, x_slit2) of the two slits."""
        center = self.nx / 2.0
        half_sep = self.slit_sep / 2.0
        return (center - half_sep, center + half_sep)

    def slit_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Exact integer x-indices belonging to Slit 1 and Slit 2."""
        c1, c2 = self.slit_centers
        half_w = self.slit_width / 2.0
        xs = np.arange(self.nx, dtype=np.float64)
        s1 = np.where((xs >= c1 - half_w) & (xs < c1 + half_w))[0]
        s2 = np.where((xs >= c2 - half_w) & (xs < c2 + half_w))[0]
        if len(s1) == 0 or len(s2) == 0:
            raise ValueError("Slit width too narrow for lattice resolution.")
        return s1, s2

    def default_steps(self) -> int:
        """
        Compute deterministic step horizon T so that all forward-moving sectors
        travel from z_src to z_det without periodic wrap-around re-entry.
        """
        dz = self.z_det - self.z_src
        min_vz = (self.clock_period - self.max_transverse_quota) / self.clock_period
        t_needed = int(np.ceil(dz / min_vz)) + self.clock_period
        # Cap strictly below periodic wrap-around time to z_det
        max_safe = self.nz - 2
        return min(t_needed, max_safe)

    def scaled(self, factor: int) -> "LatticeConfig":
        """Return a proportionally scaled lattice configuration (e.g., factor=2 for 2*Nx, 2*Nz)."""
        if factor < 1:
            raise ValueError("Scale factor must be >= 1.")
        return LatticeConfig(
            nx=self.nx * factor,
            nz=self.nz * factor,
            z_src=self.z_src * factor,
            z_wall=self.z_wall * factor,
            z_det=self.z_det * factor,
            slit_sep=self.slit_sep * factor,
            slit_width=self.slit_width * factor,
            clock_period=self.clock_period,
            max_transverse_quota=self.max_transverse_quota,
            wavelength_lat=self.wavelength_lat * factor,
            base_weight=self.base_weight,
            a_spacing=self.a_spacing / factor,
            tau_step=self.tau_step / factor,
        )


@dataclass(frozen=True)
class SimulationRunResult:
    """Output of a single deterministic CA run for one slit configuration."""

    config: LatticeConfig
    slit_config: SlitConfig
    mode: InitMode
    correlation_eta: float
    steps: int
    detector_counts: np.ndarray  # shape (nx,), exact integer arrivals at z_det
    initial_total_particles: int
    final_total_particles: int
    particle_history: np.ndarray  # shape (steps + 1,), total particles at every t
    final_state: np.ndarray  # shape (nx, nz, 4, M), exact int64 ontological state


class ReversibleDoubleSlitCA:
    """
    2D strictly deterministic and reversible cellular automaton.

    State tensor S has shape (nx, nz, 4, M) with dtype=np.int64, where:
      - (x, z) in {0..nx-1} x {0..nz-1} are discrete lattice coordinates
      - d in {0 (+z), 1 (-z), 2 (+x), 3 (-x)} are nearest-neighbor velocity channels
      - phi in {0..M-1} encodes (q, r) with q in Z_Q (sector) and r in Z_R (clock)

    One forward step is the exact bijection:
        S(t + 1) = U_advect(U_scatter(S(t)))
    One inverse step is the exact transpose/inverse bijection:
        S(t)     = U_scatter^{-1}(U_advect^{-1}(S(t + 1)))
    """

    def __init__(self, config: LatticeConfig) -> None:
        self.config = config
        self._quotas = config.sector_quotas
        self._R = config.clock_period
        self._Q = config.n_sectors

    def build_wall_mask(self, slit_config: SlitConfig) -> np.ndarray:
        """
        Return boolean wall mask of shape (nx, nz).
        True marks opaque barrier cells at z = z_wall; False marks free/slit cells.
        """
        mask = np.zeros((self.config.nx, self.config.nz), dtype=bool)
        mask[:, self.config.z_wall] = True

        s1, s2 = self.config.slit_indices()
        if slit_config == "C1":
            mask[s1, self.config.z_wall] = False
        elif slit_config == "C2":
            mask[s2, self.config.z_wall] = False
        elif slit_config == "C12":
            mask[s1, self.config.z_wall] = False
            mask[s2, self.config.z_wall] = False
        else:
            raise ValueError(f"Unknown slit_config: {slit_config}")
        return mask

    def _apply_conditional_direction_swaps_5d(self, arr5: np.ndarray) -> None:
        """
        In-place involutive direction swap sigma_q(d) on a 5D state tensor
        of shape (nx, nz, 4, Q, R).

        For each sector q with s_q != 0, swaps occur at two distinct clock ticks:
          r_on = 1  and  r_off = 1 + |s_q|  (both in {1, ..., R - 1}).
        - If s_q > 0: swaps (0 <-> 2) and (1 <-> 3)  (+z <-> +x, -z <-> -x)
        - If s_q < 0: swaps (0 <-> 3) and (1 <-> 2)  (+z <-> -x, -z <-> +x)
        Because each swap is an involution (sigma^2 = I), this method is its own inverse.
        """
        for q, sq in enumerate(self._quotas):
            if sq == 0:
                continue
            r_ticks = (1, 1 + abs(int(sq)))
            if sq > 0:
                for rt in r_ticks:
                    tmp0 = arr5[:, :, DIR_POS_Z, q, rt].copy()
                    arr5[:, :, DIR_POS_Z, q, rt] = arr5[:, :, DIR_POS_X, q, rt]
                    arr5[:, :, DIR_POS_X, q, rt] = tmp0

                    tmp1 = arr5[:, :, DIR_NEG_Z, q, rt].copy()
                    arr5[:, :, DIR_NEG_Z, q, rt] = arr5[:, :, DIR_NEG_X, q, rt]
                    arr5[:, :, DIR_NEG_X, q, rt] = tmp1
            else:
                for rt in r_ticks:
                    tmp0 = arr5[:, :, DIR_POS_Z, q, rt].copy()
                    arr5[:, :, DIR_POS_Z, q, rt] = arr5[:, :, DIR_NEG_X, q, rt]
                    arr5[:, :, DIR_NEG_X, q, rt] = tmp0

                    tmp1 = arr5[:, :, DIR_NEG_Z, q, rt].copy()
                    arr5[:, :, DIR_NEG_Z, q, rt] = arr5[:, :, DIR_POS_X, q, rt]
                    arr5[:, :, DIR_POS_X, q, rt] = tmp1

    @staticmethod
    def _apply_wall_bounce(out5: np.ndarray, src5: np.ndarray, wall_mask: np.ndarray) -> None:
        """Overwrite wall cells with specular bounce-back involution (0 <-> 1, 2 <-> 3)."""
        wx, wz = np.nonzero(wall_mask)
        wall_src = src5[wx, wz]
        out5[wx, wz, DIR_POS_Z] = wall_src[:, DIR_NEG_Z]
        out5[wx, wz, DIR_NEG_Z] = wall_src[:, DIR_POS_Z]
        out5[wx, wz, DIR_POS_X] = wall_src[:, DIR_NEG_X]
        out5[wx, wz, DIR_NEG_X] = wall_src[:, DIR_POS_X]

    def scatter_forward(self, state: np.ndarray, wall_mask: np.ndarray) -> np.ndarray:
        """Apply strictly local on-site bijection U_scatter."""
        nx, nz = self.config.nx, self.config.nz
        s5 = state.reshape(nx, nz, NUM_DIRS, self._Q, self._R)

        # Free cells: (1) advance discrete phase clock r -> (r + 1) mod R, (2) involutive direction swap
        out5 = np.roll(s5, shift=1, axis=4)
        self._apply_conditional_direction_swaps_5d(out5)

        # Wall cells: specular bounce-back involution (0 <-> 1, 2 <-> 3)
        self._apply_wall_bounce(out5, s5, wall_mask)

        return out5.reshape(nx, nz, NUM_DIRS, self.config.n_phases)

    def scatter_backward(self, state: np.ndarray, wall_mask: np.ndarray) -> np.ndarray:
        """Apply exact inverse bijection U_scatter^{-1} = U_scatter^T."""
        nx, nz = self.config.nx, self.config.nz
        s5 = state.reshape(nx, nz, NUM_DIRS, self._Q, self._R)

        # Inverse order on free cells: (1) same involutive direction swap, (2) decrement clock r -> (r - 1) mod R
        tmp5 = s5.copy()
        self._apply_conditional_direction_swaps_5d(tmp5)
        out5 = np.roll(tmp5, shift=-1, axis=4)

        # Wall bounce-back is an involution (its own inverse)
        self._apply_wall_bounce(out5, s5, wall_mask)

        return out5.reshape(nx, nz, NUM_DIRS, self.config.n_phases)

    def advect_forward(self, state: np.ndarray) -> np.ndarray:
        """
        Apply strictly nearest-neighbor advection bijection U_advect.
        Every excitation moves by exactly 1 lattice site (|dx| + |dz| = 1, v = c_red).
        """
        out = np.empty_like(state)
        out[:, :, DIR_POS_Z, :] = np.roll(state[:, :, DIR_POS_Z, :], shift=1, axis=1)
        out[:, :, DIR_NEG_Z, :] = np.roll(state[:, :, DIR_NEG_Z, :], shift=-1, axis=1)
        out[:, :, DIR_POS_X, :] = np.roll(state[:, :, DIR_POS_X, :], shift=1, axis=0)
        out[:, :, DIR_NEG_X, :] = np.roll(state[:, :, DIR_NEG_X, :], shift=-1, axis=0)
        return out

    def advect_backward(self, state: np.ndarray) -> np.ndarray:
        """Apply exact inverse advection bijection U_advect^{-1} = U_advect^T."""
        out = np.empty_like(state)
        out[:, :, DIR_POS_Z, :] = np.roll(state[:, :, DIR_POS_Z, :], shift=-1, axis=1)
        out[:, :, DIR_NEG_Z, :] = np.roll(state[:, :, DIR_NEG_Z, :], shift=1, axis=1)
        out[:, :, DIR_POS_X, :] = np.roll(state[:, :, DIR_POS_X, :], shift=-1, axis=0)
        out[:, :, DIR_NEG_X, :] = np.roll(state[:, :, DIR_NEG_X, :], shift=1, axis=0)
        return out

    def step_forward(self, state: np.ndarray, wall_mask: np.ndarray) -> np.ndarray:
        """One forward ontological step U(tau) = U_advect o U_scatter."""
        return self.advect_forward(self.scatter_forward(state, wall_mask))

    def step_backward(self, state: np.ndarray, wall_mask: np.ndarray) -> np.ndarray:
        """One inverse ontological step U^{-1}(tau) = U_scatter^{-1} o U_advect^{-1}."""
        return self.scatter_backward(self.advect_backward(state), wall_mask)

    def build_initial_state(
        self,
        slit_config: SlitConfig,
        mode: InitMode = "mode_a",
        correlation_eta: float = 1.0,
    ) -> np.ndarray:
        """
        Construct the deterministic initial ontological state S(0) at z = z_src.

        - mode_a (Local Independent):
            Identical source microstate distribution independent of slit_config C.
        - mode_b (Superdeterministic Phase Correlation):
            For C1 and C2 (single slit open), uses the unmodulated source distribution.
            For C12 (both slits open), initial discrete phase microstates (x_0, phi_0)
            at z_src are deterministically correlated with the global two-slit
            configuration via the lattice path-phase resonance with strength eta in [0, 1].
            When eta = 0, mode_b reduces bit-for-bit to mode_a.
        """
        if not (0.0 <= correlation_eta <= 1.0):
            raise ValueError("correlation_eta must be in [0.0, 1.0].")

        cfg = self.config
        state = np.zeros((cfg.nx, cfg.nz, NUM_DIRS, cfg.n_phases), dtype=np.int64)
        s5 = state.reshape(cfg.nx, cfg.nz, NUM_DIRS, self._Q, self._R)

        # Smooth deterministic angular envelope w_base(q) > 0
        s_norm = self._quotas.astype(np.float64) / (cfg.max_transverse_quota + 1.0)
        base_env = cfg.base_weight * (np.cos(0.5 * np.pi * s_norm) ** 2)

        xs = np.arange(cfg.nx, dtype=np.float64)

        def forward_clock_ticks(sq: int) -> List[int]:
            """Clock ticks r where a forward-propagating sector-q particle is in d=+z."""
            if sq == 0:
                return list(range(self._R))
            return [0] + list(range(1 + abs(sq), self._R))

        if mode == "mode_a" or slit_config != "C12" or correlation_eta == 0.0:
            for q, sq in enumerate(self._quotas):
                r_ticks = forward_clock_ticks(int(sq))
                w_per_tick = max(1, int(np.rint(base_env[q] / len(r_ticks))))
                for r in r_ticks:
                    s5[:, cfg.z_src, DIR_POS_Z, q, r] = w_per_tick
            return state

        if mode != "mode_b":
            raise ValueError(f"Unknown mode: {mode}")

        # Mode B (C12): deterministic superdeterministic phase-wall correlation
        dz_total = float(cfg.z_det - cfg.z_src)
        L_screen = float(cfg.z_det - cfg.z_wall)
        c1, c2 = cfg.slit_centers
        k_lat = 2.0 * np.pi / cfg.wavelength_lat

        for q, sq in enumerate(self._quotas):
            sq_int = int(sq)
            r_ticks = forward_clock_ticks(sq_int)
            slope = float(sq_int) / float(self._R - abs(sq_int))
            x_det_pred = (xs + dz_total * slope) % cfg.nx
            r1 = np.sqrt((x_det_pred - c1) ** 2 + L_screen ** 2)
            r2 = np.sqrt((x_det_pred - c2) ** 2 + L_screen ** 2)
            delta_phi = k_lat * (r1 - r2)
            modulation = (1.0 - correlation_eta) + correlation_eta * (1.0 + np.cos(delta_phi))
            w_xq = np.rint((base_env[q] / len(r_ticks)) * modulation).astype(np.int64)
            w_xq = np.maximum(0, w_xq)
            for r in r_ticks:
                s5[:, cfg.z_src, DIR_POS_Z, q, r] = w_xq

        return state

    def run(
        self,
        slit_config: SlitConfig,
        mode: InitMode = "mode_a",
        correlation_eta: float = 1.0,
        steps: int | None = None,
    ) -> SimulationRunResult:
        """
        Run the deterministic ontological evolution for T steps and record exact
        forward-crossing arrivals at the detector screen z = z_det.
        """
        T = self.config.default_steps() if steps is None else steps
        wall_mask = self.build_wall_mask(slit_config)
        state = self.build_initial_state(
            slit_config=slit_config,
            mode=mode,
            correlation_eta=correlation_eta,
        )

        initial_total = int(state.sum())
        particle_history = np.empty(T + 1, dtype=np.int64)
        particle_history[0] = initial_total

        detector_counts = np.zeros(self.config.nx, dtype=np.int64)
        z_det = self.config.z_det

        for t in range(1, T + 1):
            state = self.step_forward(state, wall_mask)
            particle_history[t] = int(state.sum())
            # Count particles crossing into z_det in forward channel d=+z (exact once-per-crossing)
            detector_counts += state[:, z_det, DIR_POS_Z, :].sum(axis=-1)

        return SimulationRunResult(
            config=self.config,
            slit_config=slit_config,
            mode=mode,
            correlation_eta=correlation_eta,
            steps=T,
            detector_counts=detector_counts,
            initial_total_particles=initial_total,
            final_total_particles=int(state.sum()),
            particle_history=particle_history,
            final_state=state,
        )

    def run_all_configurations(
        self,
        mode: InitMode = "mode_a",
        correlation_eta: float = 1.0,
        steps: int | None = None,
    ) -> Dict[SlitConfig, SimulationRunResult]:
        """Run C1, C2, and C12 under the same lattice configuration and mode."""
        return {
            cfg_name: self.run(
                slit_config=cfg_name,
                mode=mode,
                correlation_eta=correlation_eta,
                steps=steps,
            )
            for cfg_name in ("C1", "C2", "C12")
        }
