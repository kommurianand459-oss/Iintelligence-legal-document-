@echo off
title Intelligent Legal Document Answering - Terminal Execution
echo ==============================================================================
echo    ⚖️ Intelligent Legal Document Answering (Terminal CLI Runner)
echo ==============================================================================
echo Running directly in terminal - No localhost URL needed!
echo.

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    python main.py
    goto end
)

if exist "C:\Users\ANAND KOMMURI\.gemini\antigravity-ide\scratch\Intelligent-Legal-Document-Answering\venv\Scripts\activate.bat" (
    call "C:\Users\ANAND KOMMURI\.gemini\antigravity-ide\scratch\Intelligent-Legal-Document-Answering\venv\Scripts\activate.bat"
    python main.py
    goto end
)

where python >nul 2>&1
if %ERRORLEVEL% equ 0 (
    python main.py
    goto end
)

echo [ERROR] Python environment not detected.
pause
exit /b 1

:end
pause
