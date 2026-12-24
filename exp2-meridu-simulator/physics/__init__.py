"""Core physics package for the MERIDU (Analogue Metric & Bogoliubov v2) 2D simulator."""

from physics.symbolic_engine import (
    DEFAULT_PARAMS,
    coherence_length,
    comoving_group_velocity_ratio,
    compile_dispersion,
    compile_fields,
    compile_hamiltonian_rhs,
    get_latex_equations,
)
from physics.ray_solver import (
    ConfigurationResult,
    ConvergenceResult,
    FeynmanExperimentResult,
    compute_adaptive_bandwidth,
    compute_dynamic_t_max,
    run_feynman_experiment,
    run_n_convergence_study,
    run_single_configuration,
)

__all__ = [
    "DEFAULT_PARAMS",
    "coherence_length",
    "comoving_group_velocity_ratio",
    "compile_dispersion",
    "compile_fields",
    "compile_hamiltonian_rhs",
    "get_latex_equations",
    "ConfigurationResult",
    "ConvergenceResult",
    "FeynmanExperimentResult",
    "compute_adaptive_bandwidth",
    "compute_dynamic_t_max",
    "run_feynman_experiment",
    "run_n_convergence_study",
    "run_single_configuration",
]
