"""Paquete de física computacional para el simulador MIW-DS.

Nota de arquitectura:
- El motor MIW (symbolic_engine, miw_hamiltonian, miw_forces, initial_conditions,
  integrators, density) no importa ni utiliza physics.reference_qm.
- physics.reference_qm se importa únicamente como referencia externa en métricas,
  experimentos, pruebas y visualización.
"""

from physics.miw_hamiltonian import (
    DEFAULT_HBAR,
    DEFAULT_MASS,
    UNITS_LABEL,
    NumericalInstabilityError,
    OutOfValidityDomainError,
    PhysicalScale,
    WorldCrossingError,
)

__all__ = [
    "DEFAULT_HBAR",
    "DEFAULT_MASS",
    "UNITS_LABEL",
    "NumericalInstabilityError",
    "OutOfValidityDomainError",
    "PhysicalScale",
    "WorldCrossingError",
]
