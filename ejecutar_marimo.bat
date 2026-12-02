@echo off
chcp 65001 >nul
title SSD300 Marimo App
cd /d "%~dp0"

echo ========================================================
echo   SSD300 Object Detection - Interfaz Web Marimo
echo ========================================================
echo.

if exist ".venv\Scripts\marimo.exe" goto run_local_venv

where marimo >nul 2>nul
if %ERRORLEVEL% EQU 0 goto run_system_marimo

where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 goto run_uv

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 goto run_python_module

echo [ERROR] No se encontro marimo, uv ni python instalado.
echo Instala los requisitos ejecutando:
echo   pip install -r requirements.txt
echo.
pause
exit /b 1

:run_local_venv
echo [INFO] Iniciando mediante el entorno virtual local...
echo [INFO] Esto puede tardar unos segundos la primera vez.
".venv\Scripts\marimo.exe" run app.py %*
goto check_exit

:run_system_marimo
echo [INFO] Iniciando con marimo del sistema...
marimo run app.py %*
goto check_exit

:run_uv
echo [INFO] Iniciando mediante uv...
uv run --extra notebook marimo run app.py %*
goto check_exit

:run_python_module
echo [INFO] Iniciando mediante python -m marimo...
python -m marimo run app.py %*
goto check_exit

:check_exit
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] La aplicacion termino con codigo de error %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
pause
