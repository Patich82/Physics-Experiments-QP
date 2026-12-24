"""Pruebas del módulo cuántico de referencia externa (aislado del motor MIW)."""

from __future__ import annotations

import numpy as np

from physics.metrics import l1_distance
from physics.reference_qm import (
    double_slit_density,
    double_slit_wavefunction,
    gaussian_width_evolution,
    single_gaussian_density,
    single_gaussian_wavefunction,
    split_step_fft,
)


def test_single_gaussian_norm_and_analytical_spreading() -> None:
    sigma = 0.5
    t_final = 2.5
    x_grid = np.linspace(-30.0, 30.0, 4096)

    rho_t = single_gaussian_density(x_grid, t=t_final, mu=0.0, sigma=sigma, hbar=1.0, m=1.0)
    norm = float(np.trapz(rho_t, x_grid))
    assert np.isclose(norm, 1.0, rtol=1e-10, atol=1e-10)

    # Segundo momento espacial <x^2> debe coincidir con S(t)^2
    s_exact = float(gaussian_width_evolution(t_final, sigma=sigma, hbar=1.0, m=1.0))
    var_num = float(np.trapz((x_grid ** 2) * rho_t, x_grid))
    assert np.isclose(np.sqrt(var_num), s_exact, rtol=1e-8, atol=1e-8)


def test_double_slit_analytical_matches_split_step_fft_and_mesh_convergence() -> None:
    d = 4.0
    sigma = 0.5
    t_final = 3.0

    # Comprobar normalización analítica
    x_fine = np.linspace(-40.0, 40.0, 4096, endpoint=False)
    rho_ana = double_slit_density(x_fine, t=t_final, d=d, sigma=sigma, hbar=1.0, m=1.0)
    assert np.isclose(float(np.trapz(rho_ana, x_fine)), 1.0, rtol=1e-10, atol=1e-10)

    # Verificar solución analítica contra split-step FFT independiente y convergencia de malla
    # Comenzamos con una malla gruesa (64 pts) donde el aliasing espectral es apreciable
    # y verificamos que el refinamiento reduce el error hasta precisión de máquina.
    errors = []
    for n_pts in [64, 128, 512, 1024]:
        x_grid = np.linspace(-40.0, 40.0, n_pts, endpoint=False)
        psi0 = double_slit_wavefunction(x_grid, t=0.0, d=d, sigma=sigma, hbar=1.0, m=1.0)
        psi_fft = split_step_fft(psi0, x_grid, t_final=t_final, n_steps=100, hbar=1.0, m=1.0)
        rho_fft = np.abs(psi_fft) ** 2
        rho_ref = double_slit_density(x_grid, t=t_final, d=d, sigma=sigma, hbar=1.0, m=1.0)

        if n_pts >= 512:
            norm_fft = float(np.trapz(rho_fft, x_grid))
            assert np.isclose(norm_fft, 1.0, rtol=1e-8, atol=1e-8)
        errors.append(l1_distance(x_grid, rho_fft, rho_ref))

    assert errors[0] > 1e-3  # Malla gruesa tiene error real de discretización
    assert errors[1] < errors[0]
    assert errors[2] < errors[1]
    assert errors[-1] < 1e-10


def test_split_step_fft_with_harmonic_potential_conserves_norm() -> None:
    """Verifica el modo con V(x) != 0 de split_step_fft (Strang splitting)."""
    x_grid = np.linspace(-12.0, 12.0, 1024, endpoint=False)
    # Estado fundamental del oscilador armónico: sigma = 1/sqrt(2) para m=omega=hbar=1
    sigma_gs = 1.0 / np.sqrt(2.0)
    psi0 = single_gaussian_wavefunction(x_grid, t=0.0, mu=0.0, sigma=sigma_gs, hbar=1.0, m=1.0)
    psi_t = split_step_fft(
        psi0,
        x_grid,
        t_final=1.0,
        n_steps=200,
        hbar=1.0,
        m=1.0,
        v_ext=lambda x: 0.5 * (x ** 2),
    )
    rho0 = np.abs(psi0) ** 2
    rhot = np.abs(psi_t) ** 2
    assert np.isclose(float(np.trapz(rhot, x_grid)), 1.0, rtol=1e-10, atol=1e-10)
    # El estado fundamental es estacionario: |psi(x,t)|^2 == |psi(x,0)|^2
    assert l1_distance(x_grid, rhot, rho0) < 1e-5
