#!/usr/bin/env bash
cd "$(dirname "$0")"

echo "========================================================"
echo "  SSD300 Object Detection - Interfaz Web Marimo"
echo "========================================================"

if [ -f ".venv/bin/marimo" ]; then
    .venv/bin/marimo run app.py "$@"
elif command -v marimo &> /dev/null; then
    marimo run app.py "$@"
elif command -v uv &> /dev/null; then
    uv run --extra notebook marimo run app.py "$@"
else
    echo "[ERROR] No se encontró marimo ni uv instalado."
    echo "Instala los requisitos con: pip install -r requirements.txt"
fi
