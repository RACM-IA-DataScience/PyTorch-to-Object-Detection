@echo off
chcp 65001 >nul
title SSD300 Object Detection
cd /d "%~dp0"

echo ========================================================
echo       SSD300 Object Detection - PyTorch
echo ========================================================
echo.

if exist ".venv\Scripts\python.exe" goto run_local_venv

where uv >nul 2>nul
if %ERRORLEVEL% EQU 0 goto run_uv

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 goto run_system_python

echo [ERROR] No se encontro uv ni python instalado en el sistema.
pause
exit /b 1

:run_local_venv
echo [INFO] Iniciando con el entorno virtual local...
".venv\Scripts\python.exe" run.py %*
goto end

:run_uv
echo [INFO] Iniciando mediante uv...
uv run python run.py %*
goto end

:run_system_python
echo [INFO] Iniciando con python del sistema...
python run.py %*
goto end

:end
if "%~1"=="" pause
