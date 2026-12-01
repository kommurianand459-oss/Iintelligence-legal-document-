# PowerShell 1-Click Runner for Intelligent Legal Document Answering
Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "   ⚖️ Intelligent Legal Document Answering (BTech AI Capstone Project)" -ForegroundColor Yellow
Write-Host "==============================================================================" -ForegroundColor Cyan

$LocalVenv = Join-Path $PSScriptRoot "venv\Scripts\python.exe"
$ScratchVenv = "C:\Users\ANAND KOMMURI\.gemini\antigravity-ide\scratch\Intelligent-Legal-Document-Answering\venv\Scripts\python.exe"

if (Test-Path $LocalVenv) {
    $PyToUse = $LocalVenv
} elseif (Test-Path $ScratchVenv) {
    $PyToUse = $ScratchVenv
} else {
    $PyToUse = "python"
}

Write-Host "Launching Streamlit application using $PyToUse..." -ForegroundColor Green
& $PyToUse -m streamlit run (Join-Path $PSScriptRoot "app.py")
