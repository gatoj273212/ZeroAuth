@echo off
title ZeroAuth Unified Launcher
cd /d "%~dp0"

echo ============================================================
echo   ZeroAuth: Trust-Aware Behavioural Authentication System
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_demo.py %*
) else (
    echo [!] Virtual environment .venv not found, using system Python...
    python run_demo.py %*
)

set "RESULT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RESULT%
