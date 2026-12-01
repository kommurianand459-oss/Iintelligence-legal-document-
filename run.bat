@echo off
title Intelligent Legal Document Answering
echo ==============================================================================
echo    Intelligent Legal Document Answering (BTech AI Capstone Project)
echo    Powered by: RAG + ChromaDB + SentenceTransformers + Streamlit
echo ==============================================================================
echo.

SET "APP_DIR=%~dp0"
SET "SCRATCH_VENV=C:\Users\ANAND KOMMURI\.gemini\antigravity-ide\scratch\Intelligent-Legal-Document-Answering\venv\Scripts\python.exe"

REM Stop any previous Streamlit instance listening on port 8501
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8501" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

cd /d "%APP_DIR%"

if exist "venv\Scripts\python.exe" (
    set "VENV_PYTHON=venv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "VENV_PYTHON=.venv\Scripts\python.exe"
) else if exist "%SCRATCH_VENV%" (
    set "VENV_PYTHON=%SCRATCH_VENV%"
) else (
    where python >nul 2>&1
    if %ERRORLEVEL% equ 0 (
        set "VENV_PYTHON=python"
    ) else (
        echo [ERROR] Python environment not detected.
        echo Install dependencies first: pip install -r requirements.txt
        pause
        exit /b 1
    )
)

echo [OK] Using Python: %VENV_PYTHON%
echo [OK] Starting Streamlit server on port 8501...
echo.
echo  ==^> Open your browser at: http://localhost:8501
echo.

"%VENV_PYTHON%" -m streamlit run app.py --server.port=8501 --server.headless=true --server.address=0.0.0.0

:end
pause
