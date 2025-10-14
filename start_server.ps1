# Crowd Density Estimation API Server Startup Script
Write-Host "🎯 Starting Crowd Density Estimation API Server..." -ForegroundColor Cyan
Write-Host ""

# Change to project directory
Set-Location $PSScriptRoot

# Activate virtual environment
Write-Host "📦 Activating virtual environment..." -ForegroundColor Yellow
try {
    & .\.venv\Scripts\Activate.ps1
    Write-Host "✅ Virtual environment activated" -ForegroundColor Green
} catch {
    Write-Host "❌ Failed to activate virtual environment. Please ensure it exists:" -ForegroundColor Red
    Write-Host "   python -m venv .venv" -ForegroundColor Yellow
    Write-Host "   .\.venv\Scripts\activate" -ForegroundColor Yellow
    Write-Host "   pip install -r backend\app\requirements.txt" -ForegroundColor Yellow
    exit 1
}

# Check dependencies
Write-Host "🔍 Checking dependencies..." -ForegroundColor Yellow
try {
    python -c "import fastapi, torch, numpy, PIL; print('✅ All dependencies available')"
} catch {
    Write-Host "❌ Some dependencies missing. Installing..." -ForegroundColor Red
    pip install -r backend\app\requirements.txt
}

Write-Host ""
Write-Host "🚀 Starting server..." -ForegroundColor Green
Write-Host "📍 Dashboard: http://localhost:8000/dashboard" -ForegroundColor Blue
Write-Host "📍 API Docs: http://localhost:8000/docs" -ForegroundColor Blue  
Write-Host "📍 Health Check: http://localhost:8000/api/health" -ForegroundColor Blue
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Try full version first, fallback to simple
Write-Host "🧠 Attempting to start full version..." -ForegroundColor Magenta

try {
    # Test if full version can be imported
    python -c "from backend.app.main import app; print('Full version ready')" *>$null
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Starting full version with advanced models..." -ForegroundColor Green
        uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
    } else {
        throw "Import failed"
    }
} catch {
    Write-Host "⚠️  Full version failed, starting simple version..." -ForegroundColor Yellow
    Write-Host "   (This provides basic functionality for testing)" -ForegroundColor Gray
    python backend\app\main_simple.py
}

Write-Host ""
Write-Host "Server stopped." -ForegroundColor Red