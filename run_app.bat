@echo off
setlocal
set "ROOT=%~dp0"
set "PY="
if exist "%ROOT%.venv\Scripts\python.exe" set "PY=%ROOT%.venv\Scripts\python.exe"
if not defined PY if exist "C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" set "PY=C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if not defined PY set "PY=python"
"%PY%" --version >nul 2>nul
if errorlevel 1 (
    echo [Memoria] Python not found.
    echo Install Python 3.10-3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    echo Then run: pip install -r requirements.txt
    pause
    exit /b 1
)
"%PY%" "%ROOT%app.py" %*
