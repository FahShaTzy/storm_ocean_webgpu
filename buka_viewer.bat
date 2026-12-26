@echo off
title Storm Ocean WebGPU - Three.js TSL
cd /d "%~dp0"
echo ======================================================
echo   Menjalankan Storm Ocean WebGPU (Three.js TSL)...
echo   Buka di browser: http://127.0.0.1:8775
echo   Gunakan Chrome/Edge terbaru untuk akselerasi WebGPU.
echo   Tekan Ctrl+C atau tutup jendela ini untuk berhenti.
echo ======================================================
start "" "http://127.0.0.1:8775"
python -m http.server 8775 --bind 127.0.0.1
pause
