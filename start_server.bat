@echo off
echo 🎯 Starting Crowd Density Estimation API Server...
echo.

REM Activate virtual environment
echo 📦 Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if dependencies are installed
echo 🔍 Checking dependencies...
python -c "import fastapi, torch, numpy, PIL; print('✅ All dependencies are available')" || (
    echo ❌ Some dependencies are missing. Installing...
    pip install -r backend\app\requirements.txt
)

echo.
echo 🚀 Starting server...
echo 📍 Dashboard: http://localhost:8000/dashboard
echo 📍 API Docs: http://localhost:8000/docs
echo 📍 Health Check: http://localhost:8000/api/health
echo.
echo Press Ctrl+C to stop the server
echo.

REM Try to start the full version first, fallback to simple version
echo 🧠 Attempting to start full version with advanced models...
python -c "from backend.app.main import app; print('✅ Full version can be loaded')" && (
    echo ✅ Starting full version...
    uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
) || (
    echo ⚠️  Full version failed, starting simple version...
    python backend\app\main_simple.py
)

pause