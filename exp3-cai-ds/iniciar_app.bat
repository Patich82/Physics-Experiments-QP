@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No se encontro el entorno virtual .venv.
    echo Crea el entorno virtual e instala requirements.txt antes de ejecutar este lanzador.
    pause
    exit /b 1
)

rem Buscar una letra de unidad libre para evitar el limite MAX_PATH (260 caracteres) de Windows en .venv
set "DRIVE="
for %%D in (Z Y X W V U T) do (
    if not exist "%%D:\" (
        set "DRIVE=%%D:"
        goto :mount
    )
)

:mount
echo ============================================================================
echo   exp3-cai-ds: Automata Celular Determinista - Doble Rendija de Feynman
echo   Iniciando interfaz Streamlit en http://localhost:8501 ...
echo ============================================================================

if defined DRIVE (
    subst !DRIVE! "%CD%"
    pushd !DRIVE!\
    "!DRIVE!\.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
    popd
    subst !DRIVE! /d >nul 2>&1
) else (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501
)

endlocal
