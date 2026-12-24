# MIW-DS — Simulador Científico Reproducible de Many Interacting Worlds en Doble Rendija

Implementación computacional y protocolo de verificación numérica del modelo **Many Interacting Worlds (MIW)** unidimensional de orden bajo aplicado a la doble rendija (`MIW-DS`), con inicialización determinista por cuantiles y comparación contra una referencia cuántica externa aislada.

> **Alcance científico:** MIW-DS no es una teoría nueva ni una teoría confirmada. Es una implementación numérica del modelo publicado por Hall, Deckert y Wiseman (2014) orientada a evaluar cuantitativamente su estabilidad, conservación de energía, convergencia con $N$, sensibilidad al suavizado y escalado energético.

## Referencias documentales

1. Hall, Deckert y Wiseman, *"Quantum Phenomena Modeled by Interactions between Many Classical Worlds"*, Physical Review X 4, 041013 (2014), arXiv:1402.6144 (ecs. 18 y 23).
2. Herrmann, Hall, Wiseman y Deckert, *"Eigenstates in the Many Interacting Worlds approach"*, arXiv:1712.01918v3.
3. Ghadimi, Hall y Wiseman, *"Nonlocality in Bell's theorem, in Bohm's theory, and in Many Interacting Worlds theorising"*, Entropy 20, 567 (2018), arXiv:1807.01568.

## Estructura del proyecto

```text
miw-ds/
├── app.py
├── requirements.txt
├── README.md
├── physics/
│   ├── __init__.py
│   ├── symbolic_engine.py
│   ├── miw_hamiltonian.py
│   ├── miw_forces.py
│   ├── initial_conditions.py
│   ├── integrators.py
│   ├── density.py
│   ├── reference_qm.py
│   └── metrics.py
├── experiments/
│   ├── run_two_worlds.py
│   ├── run_ground_state.py
│   ├── run_double_slit.py
│   ├── run_convergence.py
│   └── run_energy_scaling.py
├── tests/
│   ├── test_symbolic_engine.py
│   ├── test_classical_limits.py
│   ├── test_two_worlds.py
│   ├── test_energy_conservation.py
│   ├── test_initial_conditions.py
│   ├── test_reference_qm.py
│   └── test_density_metrics.py
└── outputs/
    └── .gitkeep
```

## Principios de arquitectura

- **Unidades adimensionales:** $\hbar = m = 1$ declaradas explícitamente en el código y la interfaz. Las conversiones a SI están separadas y documentadas en `physics/miw_hamiltonian.py`.
- **Aislamiento de la mecánica cuántica:** Ningún módulo del motor MIW (`symbolic_engine`, `miw_hamiltonian`, `miw_forces`, `initial_conditions`, `integrators`, `density`) importa `physics/reference_qm.py`.
- **Inicialización determinista:** Cuantiles exactos $x_n^{(C)}(0) = F_C^{-1}((n - 1/2)/N)$ con `scipy.optimize.brentq` para la mezcla $C = 12$ y $p_n(0) = 0$.
- **Verificación estricta:** Cualquier `NaN`, infinito o violación del orden $x_1 < \dots < x_N$ lanza un error explícito. Si se define un límite de velocidad $c$ y $\max |p_n/m| > c$, la corrida se detiene y queda marcada como `"fuera del dominio de validez"`.

## Instrucciones de ejecución

Desde la carpeta `miw-ds/`:

```powershell
# 1. Instalar dependencias (si no están instaladas)
pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas unitarias
pytest -v

# 3. Ejecutar experimentos reproducibles (Fases 1-4)
python experiments/run_two_worlds.py
python experiments/run_ground_state.py
python experiments/run_double_slit.py
python experiments/run_convergence.py
python experiments/run_energy_scaling.py

# 4. Lanzar la interfaz científica Streamlit (Fase 5)
streamlit run app.py
```
