"""Core physics package for the MERIDU (Analogue Metric & Threshold) 2D simulator."""

from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    compile_dispersion,
    compile_fields,
    compile_hamiltonian_rhs,
    get_latex_equations,
    group_velocity_ratio,
)
from physics.ray_solver import (
    ConfigurationResult,
    FeynmanExperimentResult,
    compute_dynamic_t_max,
    run_feynman_experiment,
    run_single_configuration,
)

__all__ = [
    "DEFAULT_PARAMS",
    "compile_dispersion",
    "compile_fields",
    "compile_hamiltonian_rhs",
    "get_latex_equations",
    "group_velocity_ratio",
    "ConfigurationResult",
    "FeynmanExperimentResult",
    "compute_dynamic_t_max",
    "run_feynman_experiment",
    "run_single_configuration",
]
