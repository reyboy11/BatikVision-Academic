@echo off
title BatikVision Academic - Python 3.11
cd /d "%~dp0"

REM This checkpoint requires Keras 3.13.2, which requires Python 3.11 or newer.
py -3.11 --version >nul 2>nul
if errorlevel 1 (
    echo Python 3.11 belum ditemukan.
    echo Instal Python 3.11 64-bit dari https://www.python.org/downloads/
    echo Saat instalasi, aktifkan Python Launcher.
    pause
    exit /b 1
)

REM Create a fresh virtual environment with Python 3.11.
if not exist ".venv\Scripts\python.exe" (
    echo Membuat virtual environment menggunakan Python 3.11...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Gagal membuat virtual environment Python 3.11.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat

echo.
echo Memasang dependensi...
python -m pip install --upgrade pip
python -m pip install --upgrade -r requirements.txt
if errorlevel 1 (
    echo.
    echo Instalasi dependensi gagal. Periksa koneksi internet.
    pause
    exit /b 1
)

echo.
echo Memeriksa versi Python, TensorFlow, dan Keras...
python -c "import sys, tensorflow as tf, keras; print('Python:', sys.version.split()[0]); print('TensorFlow:', tf.__version__); print('Keras:', keras.__version__); assert sys.version_info >= (3,11); assert keras.__version__ == '3.13.2'"
if errorlevel 1 (
    echo Pemeriksaan versi gagal. Pastikan Python 3.11 dan Keras 3.13.2 digunakan.
    pause
    exit /b 1
)

echo.
echo Menjalankan BatikVision...
python -m streamlit run app.py
pause
