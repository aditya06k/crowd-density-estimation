#!/usr/bin/env python
"""
Startup script for the Crowd Density Estimation API server.
This script ensures proper Python path configuration and module loading.
"""

import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Set PYTHONPATH environment variable
os.environ['PYTHONPATH'] = str(backend_dir) + os.pathsep + os.environ.get('PYTHONPATH', '')

if __name__ == "__main__":
    import uvicorn
    
    print("🎯 Starting Crowd Density Estimation API Server...")
    print(f"📁 Backend directory: {backend_dir}")
    print(f"🐍 Python path: {sys.path[:3]}...")  # Show first 3 paths
    
    try:
        # Import the app to test if everything works
        from app.main import app
        print("✅ Successfully imported FastAPI app")
        
        # Start the server
        uvicorn.run(
            "app.main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="info"
        )
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("🔧 Trying alternative import method...")
        
        # Try direct path approach
        sys.path.insert(0, str(backend_dir / "app"))
        try:
            from main import app
            print("✅ Successfully imported with alternative method")
            
            uvicorn.run(
                "main:app",
                host="0.0.0.0", 
                port=8000,
                reload=True,
                log_level="info"
            )
        except ImportError as e2:
            print(f"❌ Still failed: {e2}")
            print("🆘 Please check your Python environment and dependencies")
            sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)