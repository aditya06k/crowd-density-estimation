import sys
import os
from pathlib import Path
import json
import time
from typing import Dict, List, Optional, Any
import logging

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
import numpy as np
import io   
import uuid
from concurrent.futures import ThreadPoolExecutor
import asyncio

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add current directory to Python path if needed
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# Simple model stub for testing
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 1, 3, padding=1)
        
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = self.conv2(x)
        return torch.relu(x)

# Simple preprocessing function
def simple_preprocess(image: Image.Image, size=(512, 512)) -> torch.Tensor:
    """Simple preprocessing function."""
    image = image.resize(size, Image.Resampling.LANCZOS)
    img_array = np.array(image).astype(np.float32) / 255.0
    
    if img_array.ndim == 2:
        img_array = np.stack([img_array, img_array, img_array], axis=-1)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = img_array[:, :, :3]  # Remove alpha channel
    
    # Convert to tensor [C, H, W]
    tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    return tensor

def create_simple_heatmap(original_image: Image.Image, density_map: np.ndarray) -> Image.Image:
    """Create a simple heatmap overlay."""
    try:
        import cv2
    except ImportError:
        logger.warning("OpenCV not available, using simple heatmap")
        # Return original image if OpenCV is not available
        return original_image
    
    # Convert original image to numpy
    original = np.array(original_image)
    
    # Ensure 2D density map
    if density_map.ndim != 2:
        density_map = np.squeeze(density_map)
    
    # Normalize density map
    if density_map.max() > 0:
        density_normalized = (density_map / density_map.max() * 255).astype(np.uint8)
    else:
        density_normalized = np.zeros_like(density_map, dtype=np.uint8)
    
    # Resize to match original image
    h_orig, w_orig = original.shape[:2]
    if density_normalized.shape != (h_orig, w_orig):
        density_normalized = cv2.resize(density_normalized, (w_orig, h_orig))
    
    # Apply colormap
    try:
        heatmap = cv2.applyColorMap(density_normalized, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Blend with original
        blended = cv2.addWeighted(original, 0.6, heatmap_rgb, 0.4, 0)
        return Image.fromarray(blended)
    except Exception as e:
        logger.warning(f"Error creating heatmap: {e}")
        return original_image

# =====================================================
# APP SETUP
# =====================================================
app = FastAPI(
    title="Crowd Density Estimation API",
    description="Simple crowd density estimation API",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

# Create directories
for directory in [UPLOADS_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Serve static directories
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

# Initialize simple models for testing
simple_models = {
    "simple_cnn": SimpleModel().to(device).eval(),
    "simple_test": SimpleModel().to(device).eval()
}

logger.info(f"Loaded {len(simple_models)} simple models for testing")

# =====================================================
# API ROUTES
# =====================================================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Crowd Density Estimation API (Simple Version)",
        "version": "2.0.0-simple",
        "available_models": list(simple_models.keys()),
        "status": "running",
        "endpoints": {
            "health": "/api/health",
            "process-image": "/api/process-image",
            "dashboard": "/dashboard"
        }
    }

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "device": str(device),
        "models_loaded": len(simple_models),
        "timestamp": time.time(),
        "version": "simple"
    }

@app.post("/api/process-image")
async def process_image(
    file: UploadFile = File(...), 
    model: str = Form("simple_cnn")
):
    """Process a single image with simple analysis."""
    
    # Validate model
    if model not in simple_models:
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{model}' not available. Available models: {list(simple_models.keys())}"
        )
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Generate unique ID and save uploaded file
        unique_id = uuid.uuid4().hex
        timestamp = int(time.time())
        saved_filename = f"{timestamp}_{unique_id}_{file.filename}"
        saved_path = UPLOADS_DIR / saved_filename
        
        # Read and save file
        content = await file.read()
        saved_path.write_bytes(content)
        
        # Load and preprocess image
        image = Image.open(io.BytesIO(content)).convert('RGB')
        input_tensor = simple_preprocess(image, size=(256, 256)).to(device)
        
        # Measure inference time
        start_time = time.time()
        
        # Model inference
        selected_model = simple_models[model]
        with torch.no_grad():
            prediction = selected_model(input_tensor)
        
        inference_time = time.time() - start_time
        
        # Convert prediction to numpy
        pred_np = prediction.cpu().numpy()
        if pred_np.ndim == 4:
            pred_np = pred_np[0, 0]  # Take first batch and channel
        elif pred_np.ndim == 3:
            pred_np = pred_np[0]
        
        # Ensure non-negative values
        pred_np = np.maximum(pred_np, 0)
        
        # Create simple heatmap
        heatmap_image = create_simple_heatmap(image, pred_np)
        
        # Save results
        result_dir = RESULTS_DIR / unique_id
        result_dir.mkdir(exist_ok=True)
        
        # Save heatmap
        heatmap_filename = f"heatmap_{model}_{timestamp}.png"
        heatmap_path = result_dir / heatmap_filename
        heatmap_image.save(heatmap_path)
        
        # Prepare response
        response_data = {
            "request_id": unique_id,
            "timestamp": timestamp,
            "model_used": model,
            "processing_time": {
                "inference_time": inference_time,
                "total_time": time.time() - start_time
            },
            "results": {
                "total_count": float(np.sum(pred_np)),
                "max_density": float(np.max(pred_np)),
                "mean_density": float(np.mean(pred_np)),
                "density_std": float(np.std(pred_np))
            },
            "files": {
                "original_image": f"/uploads/{saved_filename}",
                "heatmap": f"/results/{unique_id}/{heatmap_filename}"
            },
            "note": "This is a simplified version for testing. Full models coming soon!"
        }
        
        return JSONResponse(response_data)
        
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    """Simple dashboard."""
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Crowd Density Estimation - Simple Dashboard</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
            .upload-section {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }}
            .info {{ background: #e3f2fd; padding: 15px; border-radius: 8px; border-left: 4px solid #2196F3; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🎯 Crowd Density Estimation - Simple Version</h1>
            <p>Testing interface for crowd density estimation API</p>
        </div>
        
        <div class="info">
            <h3>ℹ️ Note</h3>
            <p>This is a simplified version running with basic models for testing purposes.</p>
            <p><strong>Device:</strong> {device}</p>
            <p><strong>Models Available:</strong> {', '.join(simple_models.keys())}</p>
        </div>
        
        <div class="upload-section">
            <h3>📤 Test Image Upload</h3>
            <form action="/api/process-image" method="post" enctype="multipart/form-data" target="_blank">
                <p>
                    <input type="file" name="file" accept="image/*" required>
                    <select name="model">
                        {''.join(f'<option value="{model}">{model}</option>' for model in simple_models.keys())}
                    </select>
                    <button type="submit" style="background: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer;">
                        Analyze Image
                    </button>
                </p>
            </form>
        </div>
        
        <div style="margin-top: 20px; text-align: center; color: #666;">
            <p>Simple Crowd Density Estimation API | For testing purposes</p>
        </div>
    </body>
    </html>
    """
    
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)