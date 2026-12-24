"""Pruebas de reconstrucción de densidad KDE y métricas cuantitativas de franjas."""

from __future__ import annotations

import numpy as np

from physics.density import (
    classical_additive_density,
    interference_discrepancy,
    reconstruct_density_kde,
)
from physics.metrics import additivity_error, find_fringe_metrics, l1_distance


def test_kde_density_is_normalized() -> None:
    worlds = np.linspace(-2.0, 2.0, 51)
    x_grid = np.linspace(-10.0, 10.0, 4001)
    rho = reconstruct_density_kde(x_grid, worlds, h=0.2)
    area = float(np.trapz(rho, x_grid))
    assert np.isclose(area, 1.0, rtol=1e-6, atol=1e-6)
    assert np.all(rho >= 0.0)


def test_additive_density_and_discrepancy() -> None:
    x_grid = np.linspace(-6.0, 6.0, 1001)
    rho1 = np.exp(-0.5 * ((x_grid + 1.5) / 0.6) ** 2)
    rho1 /= np.trapz(rho1, x_grid)
    rho2 = np.exp(-0.5 * ((x_grid - 1.5) / 0.6) ** 2)
    rho2 /= np.trapz(rho2, x_grid)
    rho_ad = classical_additive_density(rho1, rho2)

    assert np.isclose(float(np.trapz(rho_ad, x_grid)), 1.0, rtol=1e-12)
    delta = interference_discrepancy(rho_ad, rho1, rho2)
    assert float(np.max(np.abs(delta))) == 0.0
    assert additivity_error(x_grid, rho_ad, rho1, rho2) == 0.0
    assert l1_distance(x_grid, rho1, rho1) == 0.0


def test_fringe_metrics_on_known_synthetic_pattern() -> None:
    """Verifica detección de máximos, mínimos, separación y visibilidad en patrón conocido."""
    x_grid = np.linspace(-10.0, 10.0, 4001)
    fringe_spacing_true = 1.5
    vis_true = 0.8
    envelope = np.exp(-0.5 * (x_grid / 5.0) ** 2)
    rho = envelope * (1.0 + vis_true * np.cos(2.0 * np.pi * x_grid / fringe_spacing_true))
    rho /= np.trapz(rho, x_grid)

    metrics = find_fringe_metrics(x_grid, rho, region=(-5.0, 5.0), prominence_fraction=0.02)
    assert metrics["n_maxima"] >= 5
    assert metrics["n_minima"] >= 4
    assert np.isclose(metrics["mean_fringe_spacing"], fringe_spacing_true, rtol=0.03)
    assert np.isclose(metrics["visibility"], vis_true, rtol=0.05)
