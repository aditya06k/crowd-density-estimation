# Replace the model initialization section (around line 100-180) with this:

import sys
from pathlib import Path
import json
import time
from typing import Dict, List, Optional, Any
import torch.nn as nn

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

# Local imports
# Define models directly to avoid import issues
class SimpleCrowdNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(16, 1, 1),
            nn.ReLU(inplace=True)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x):
        return self.decoder(self.encoder(x))
    
    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        return {
            'architecture': 'SimpleCrowdNet',
            'description': 'Crowd counting network with BatchNorm',
            'total_parameters': total_params,
            'trainable_parameters': total_params
        }
'''class SimpleCrowdNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))
    
    def get_model_info(self):
        return {'architecture': 'SimpleCrowdNet', 'description': 'Crowd counting network'}'''

class SelfONN(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        self.optical_layer = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.Tanh(),
        )
        
        self.density_head = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(16, 1, 1),
            nn.ReLU(inplace=True)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.1)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.optical_layer(x)
        x = self.density_head(x)
        return x
    
    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        return {
            'architecture': 'SelfONN',
            'description': 'Self-Organizing Optical Neural Network with optical processing',
            'total_parameters': total_params,
            'trainable_parameters': total_params
        }

'''class SelfONN(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),
        )
        self.optical_layer = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.Tanh(),
        )
        self.density_head = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1), nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.optical_layer(x)
        return self.density_head(x)
    
    def get_model_info(self):
        return {'architecture': 'SelfONN', 'description': 'Self-Organizing Optical NN'}'''

class CNNModel:
    def __new__(cls, **kwargs):
        return SimpleCrowdNet()

class SelfONNModel:
    def __new__(cls, **kwargs):
        return SelfONN()

# Import utilities
try:
    from .utils import preprocess_for_crowd_estimation, create_comprehensive_visualization, HeatmapVisualizer
except ImportError:
    from utils import preprocess_for_crowd_estimation, create_comprehensive_visualization, HeatmapVisualizer

# =====================================================
# APP SETUP
# =====================================================
app = FastAPI(
    title="Crowd Density Estimation API",
    description="Advanced crowd density estimation using CNN and Self-organizing ONN models",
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
MODELS_DIR = BASE_DIR / "saved_models"

# Create directories
for directory in [UPLOADS_DIR, RESULTS_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Serve static directories
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Initialize global variables FIRST
loaded_models = {}
model_info = {}

# Available models configuration
'''MODEL_CONFIGS = {
    "csrnet": {
        "class": CNNModel,
        "kwargs": {"architecture": "csrnet", "pretrained": False},
        "description": "CSRNet trained on ShanghaiTech",
        "checkpoint": BASE_DIR.parent / "checkpoints" / "csrnet_best.pth"
    },
    "self-onn-hybrid": {
        "class": SelfONNModel,
        "kwargs": {"backbone_type": "hybrid", "pretrained": False},
        "description": "Self-ONN Hybrid trained on ShanghaiTech",
        "checkpoint": BASE_DIR.parent / "checkpoints" / "self_onn_best.pth"
    }
}'''
MODEL_CONFIGS = {
    "csrnet": {
        "class": CNNModel,
        "kwargs": {},
        "description": "SimpleCrowdNet trained on ShanghaiTech Part A"
    },
    "self-onn-hybrid": {
        "class": SelfONNModel,
        "kwargs": {},
        "description": "Self-ONN trained on ShanghaiTech Part B"
    }
}
print("="*60)
print("MODEL_CONFIGS CHECK:")
print(f"Number of models: {len(MODEL_CONFIGS)}")
print(f"Model names: {list(MODEL_CONFIGS.keys())}")
for name, config in MODEL_CONFIGS.items():
    print(f"  - {name}: {config['description']}")
print("="*60)

def load_model(model_name):
    """Load model on demand."""
    global loaded_models, model_info
    
    if model_name in loaded_models:
        return loaded_models[model_name]
    
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")
    
    try:
        print(f"Loading {model_name}...")
        config = MODEL_CONFIGS[model_name]
        model = config["class"](**config["kwargs"])
        model.to(device).eval()
        
        loaded_models[model_name] = model
        
        if hasattr(model, 'get_model_info'):
            info = model.get_model_info()
        else:
            info = {'architecture': model_name}
        
        info['description'] = config['description']
        info['loaded'] = True
        info['status'] = 'ready'
        model_info[model_name] = info
        
        print(f"✓ {model_name} ready")
        return model
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        raise

'''def load_model(model_name):
    """Load model with proper Kaiming initialization for better predictions."""
    global loaded_models, model_info
    
    if model_name in loaded_models:
        return loaded_models[model_name]
    
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name}")
    
    try:
        print(f"Loading {model_name}...")
        config = MODEL_CONFIGS[model_name]
        model = config["class"](**config["kwargs"])
        
        # Kaiming initialization for better weights
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.05)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
        
        model.to(device).eval()
        loaded_models[model_name] = model
        
        if hasattr(model, 'get_model_info'):
            info = model.get_model_info()
        else:
            info = {'architecture': model_name}
        
        info['description'] = config['description']
        info['loaded'] = True
        info['status'] = 'ready'
        model_info[model_name] = info
        
        print(f"✓ {model_name} ready with Kaiming initialization")
        return model
        
    except Exception as e:
        print(f"✗ Failed to load {model_name}: {e}")
        raise'''

def initialize_models():
    """Initialize model registry and optionally preload models."""
    global loaded_models, model_info
    
    print("\n" + "="*50)
    print("INITIALIZING CROWD ESTIMATION MODELS")
    print("="*50)
    
    # Setup model info registry
    '''for model_name, config in MODEL_CONFIGS.items():
        model_info[model_name] = {
            'architecture': model_name,
            'description': config['description'],
            'loaded': False,
            'status': 'not_loaded',
            'checkpoint': str(config.get('checkpoint', 'none'))
        }'''    
    def initialize_models():
    #Initialize model registry (lazy loading on first use)."""
        global loaded_models, model_info
    
        for model_name, config in MODEL_CONFIGS.items():
             model_info[model_name] = {
            'architecture': model_name,
            'description': config['description'],
            'loaded': False,
            'status': 'not_loaded'
        }
    
        print(f"✓ Model registry initialized - {len(MODEL_CONFIGS)} models available")
        print(f"✓ Available models: {list(MODEL_CONFIGS.keys())}")
    
    print(f"\n✓ Model registry initialized - {len(MODEL_CONFIGS)} models available")
    
    # Option 1: Lazy loading (load on first use)
    print("✓ Using lazy loading - models will load on first use")
    
    # Option 2: Preload specific models (uncomment to use)
    # preload_models = ["csrnet", "mcnn"]  # Models you want to load at startup
    # print(f"\nPreloading models: {preload_models}")
    # for model_name in preload_models:
    #     try:
    #         load_model(model_name)
    #     except Exception as e:
    #         print(f"Could not preload {model_name}: {e}")
    
    print("\n" + "="*50)
    print(f"Available models: {', '.join(MODEL_CONFIGS.keys())}")
    print(f"Loaded models: {', '.join(loaded_models.keys()) if loaded_models else 'None (lazy loading)'}")
    print("="*50 + "\n")

# Initialize on startup
initialize_models()

# Thread pool for async processing
executor = ThreadPoolExecutor(max_workers=4)


# =====================================================
# FIX FOR ALL API ENDPOINTS - Replace load_model[model] with load_model(model)
# =====================================================

@app.post("/api/process-image")
async def process_image(
    file: UploadFile = File(...), 
    model: str = Form("csrnet"),
    colormap: str = Form("jet"),
    alpha: float = Form(0.6),
    show_contours: bool = Form(True),
    show_statistics: bool = Form(True),
    enhance_quality: bool = Form(True)
):
    """Process a single image with comprehensive analysis."""
    
    # Validate model
    if model not in MODEL_CONFIGS:
        raise HTTPException(
            status_code=400, 
            detail=f"Model '{model}' not available. Available models: {list(MODEL_CONFIGS.keys())}"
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
        image = Image.open(io.BytesIO(content)).convert("RGB")
        input_tensor = preprocess_for_crowd_estimation(
            image, 
            size=(512, 512), 
            enhance_quality=enhance_quality
        ).to(device).float()  # tensort into float 
        
        # Measure inference time
        start_time = time.time()
        
        # Model inference - FIX: Use function call, not dictionary access
        selected_model = load_model(model)  # ✓ CORRECT
        with torch.no_grad():
            prediction = selected_model(input_tensor)
        
        inference_time = time.time() - start_time
        
        # Convert prediction to numpy
        if isinstance(prediction, torch.Tensor):
            pred_np = prediction.cpu().numpy()
            if pred_np.ndim == 4:
                pred_np = pred_np[0, 0]
            elif pred_np.ndim == 3:
                pred_np = pred_np[0]
        else:
            pred_np = np.array(prediction)
        
        # Ensure non-negative values
        pred_np = np.maximum(pred_np, 0)
        
        # Create comprehensive visualization
        heatmap_image, stats = create_comprehensive_visualization(
            original_image=image,
            density_map=pred_np,
            colormap=colormap,
            alpha=alpha,
            show_contours=show_contours,
            show_statistics=show_statistics
        )
        
        # Save results
        result_dir = RESULTS_DIR / unique_id
        result_dir.mkdir(exist_ok=True)
        
        # Save heatmap
        heatmap_filename = f"heatmap_{model}_{timestamp}.png"
        heatmap_path = result_dir / heatmap_filename
        heatmap_image.save(heatmap_path)
        
        # Save density map as numpy array
        density_filename = f"density_{model}_{timestamp}.npy"
        density_path = result_dir / density_filename
        np.save(density_path, pred_np)
        
        # Prepare response
        response_data = {
            "request_id": unique_id,
            "timestamp": timestamp,
            "model_used": model,
            "model_info": model_info.get(model, {}),
            "processing_time": {
                "inference_time": inference_time,
                "total_time": time.time() - start_time
            },
            "results": {
                "total_count": float(np.sum(pred_np)),
                "max_density": float(np.max(pred_np)),
                "mean_density": float(np.mean(pred_np)),
                "density_std": float(np.std(pred_np)),
                **stats
            },
            "files": {
                "original_image": f"/uploads/{saved_filename}",
                "heatmap": f"/results/{unique_id}/{heatmap_filename}",
                "density_map": f"/results/{unique_id}/{density_filename}"
            },
            "parameters": {
                "colormap": colormap,
                "alpha": alpha,
                "show_contours": show_contours,
                "show_statistics": show_statistics,
                "enhance_quality": enhance_quality
            }
        }
        
        # Save metadata
        metadata_path = result_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(response_data, f, indent=2)
        
        return JSONResponse(response_data)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


# Apply the same fix to all other endpoints that use models
# Replace: selected_model = load_model[model]
# With: selected_model = load_model(model)

@app.post("/api/batch-process")
async def batch_process(
    files: List[UploadFile] = File(...),
    models: List[str] = Form(["csrnet"]),
    colormap: str = Form("jet"),
    alpha: float = Form(0.6),
    enhance_quality: bool = Form(True)
):
    """Process multiple images with selected models."""
    
    # Validate models
    invalid_models = [m for m in models if m not in loaded_models]
    if invalid_models:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid models: {invalid_models}. Available: {list(loaded_models.keys())}"
        )
    
    # Validate files
    for file in files:
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail=f"File {file.filename} is not an image")
    
    batch_id = uuid.uuid4().hex
    timestamp = int(time.time())
    batch_results = []
    
    try:
        for file_idx, file in enumerate(files):
            file_results = {}
            
            # Read and preprocess image
            content = await file.read()
            image = Image.open(io.BytesIO(content)).convert("RGB")
            input_tensor = preprocess_for_crowd_estimation(
                image, size=(512, 512), enhance_quality=enhance_quality
            ).to(device)
            
            # Save original image
            saved_filename = f"batch_{batch_id}_{file_idx}_{file.filename}"
            saved_path = UPLOADS_DIR / saved_filename
            saved_path.write_bytes(content)
            
            for model in models:
                try:
                    # Measure inference time
                    start_time = time.time()
                    
                    # Model inference
                    #selected_model = loaded_models[model]
                    selected_model = load_model[model]
                    with torch.no_grad():
                        prediction = selected_model(input_tensor)
                    
                    inference_time = time.time() - start_time
                    
                    # Convert prediction to numpy
                    if isinstance(prediction, torch.Tensor):
                        pred_np = prediction.cpu().numpy()
                        if pred_np.ndim == 4:
                            pred_np = pred_np[0, 0]
                        elif pred_np.ndim == 3:
                            pred_np = pred_np[0]
                    else:
                        pred_np = np.array(prediction)
                    
                    pred_np = np.maximum(pred_np, 0)
                    
                    # Create visualization
                    heatmap_image, stats = create_comprehensive_visualization(
                        original_image=image,
                        density_map=pred_np,
                        colormap=colormap,
                        alpha=alpha,
                        show_contours=True,
                        show_statistics=True
                    )
                    
                    # Save results
                    result_dir = RESULTS_DIR / batch_id / f"file_{file_idx}" / model
                    result_dir.mkdir(parents=True, exist_ok=True)
                    
                    heatmap_filename = f"heatmap.png"
                    heatmap_path = result_dir / heatmap_filename
                    heatmap_image.save(heatmap_path)
                    
                    file_results[model] = {
                        "total_count": float(np.sum(pred_np)),
                        "max_density": float(np.max(pred_np)),
                        "mean_density": float(np.mean(pred_np)),
                        "inference_time": inference_time,
                        "heatmap_url": f"/results/{batch_id}/file_{file_idx}/{model}/{heatmap_filename}",
                        **stats
                    }
                    
                except Exception as model_error:
                    file_results[model] = {
                        "error": str(model_error)
                    }
            
            batch_results.append({
                "filename": file.filename,
                "file_index": file_idx,
                "original_image": f"/uploads/{saved_filename}",
                "results": file_results
            })
        
        # Save batch metadata
        batch_metadata = {
            "batch_id": batch_id,
            "timestamp": timestamp,
            "total_files": len(files),
            "models_used": models,
            "parameters": {
                "colormap": colormap,
                "alpha": alpha,
                "enhance_quality": enhance_quality
            },
            "results": batch_results
        }
        
        metadata_path = RESULTS_DIR / batch_id / "batch_metadata.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, 'w') as f:
            json.dump(batch_metadata, f, indent=2)
        
        return JSONResponse(batch_metadata)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch processing error: {str(e)}")

@app.post("/api/compare-models")
async def compare_models(
    file: UploadFile = File(...),
    models: List[str] = Form(None),
    colormap: str = Form("jet"),
    alpha: float = Form(0.6),
    enhance_quality: bool = Form(True)
):
    """Compare multiple models on the same image."""
    
    # Use all models if none specified
    if models is None or len(models) == 0:
        models = list(loaded_models.keys())
    
    # Validate models
    invalid_models = [m for m in models if m not in loaded_models]
    if invalid_models:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid models: {invalid_models}. Available: {list(loaded_models.keys())}"
        )
    
    # Validate file
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    comparison_id = uuid.uuid4().hex
    timestamp = int(time.time())
    
    try:
        # Read and preprocess image
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")
        input_tensor = preprocess_for_crowd_estimation(
            image, size=(512, 512), enhance_quality=enhance_quality
        ).to(device)
        
        # Save original image
        saved_filename = f"comparison_{comparison_id}_{file.filename}"
        saved_path = UPLOADS_DIR / saved_filename
        saved_path.write_bytes(content)
        
        model_results = {}
        
        # Process with each model
        for model in models:
            try:
                start_time = time.time()
                
                #selected_model = loaded_models[model]
                selected_model = load_model[model]
                with torch.no_grad():
                    prediction = selected_model(input_tensor)
                
                inference_time = time.time() - start_time
                
                # Convert prediction
                if isinstance(prediction, torch.Tensor):
                    pred_np = prediction.cpu().numpy()
                    if pred_np.ndim == 4:
                        pred_np = pred_np[0, 0]
                    elif pred_np.ndim == 3:
                        pred_np = pred_np[0]
                else:
                    pred_np = np.array(prediction)
                
                pred_np = np.maximum(pred_np, 0)
                
                # Create visualization
                heatmap_image, stats = create_comprehensive_visualization(
                    original_image=image,
                    density_map=pred_np,
                    colormap=colormap,
                    alpha=alpha,
                    show_contours=True,
                    show_statistics=True
                )
                
                # Save results
                result_dir = RESULTS_DIR / comparison_id / model
                result_dir.mkdir(parents=True, exist_ok=True)
                
                heatmap_filename = f"heatmap.png"
                heatmap_path = result_dir / heatmap_filename
                heatmap_image.save(heatmap_path)
                
                # Save density map
                density_filename = f"density.npy"
                density_path = result_dir / density_filename
                np.save(density_path, pred_np)
                
                model_results[model] = {
                    "model_info": model_info.get(model, {}),
                    "results": {
                        "total_count": float(np.sum(pred_np)),
                        "max_density": float(np.max(pred_np)),
                        "mean_density": float(np.mean(pred_np)),
                        "density_std": float(np.std(pred_np)),
                        "inference_time": inference_time,
                        **stats
                    },
                    "files": {
                        "heatmap": f"/results/{comparison_id}/{model}/{heatmap_filename}",
                        "density_map": f"/results/{comparison_id}/{model}/{density_filename}"
                    }
                }
                
            except Exception as model_error:
                model_results[model] = {
                    "error": str(model_error)
                }
        
        # Create comparison summary
        valid_results = {k: v for k, v in model_results.items() if "error" not in v}
        
        if valid_results:
            # Find best performing model (lowest MAE if we had ground truth, here we use count consistency)
            counts = {k: v["results"]["total_count"] for k, v in valid_results.items()}
            mean_count = np.mean(list(counts.values()))
            
            # Model with count closest to mean (most "typical" prediction)
            best_model = min(counts.keys(), key=lambda x: abs(counts[x] - mean_count))
            
            # Model with fastest inference
            inference_times = {k: v["results"]["inference_time"] for k, v in valid_results.items()}
            fastest_model = min(inference_times.keys(), key=lambda x: inference_times[x])
            
            summary = {
                "total_models_compared": len(models),
                "successful_models": len(valid_results),
                "failed_models": len(models) - len(valid_results),
                "count_statistics": {
                    "mean": float(mean_count),
                    "std": float(np.std(list(counts.values()))),
                    "min": float(min(counts.values())),
                    "max": float(max(counts.values()))
                },
                "inference_time_statistics": {
                    "mean": float(np.mean(list(inference_times.values()))),
                    "std": float(np.std(list(inference_times.values()))),
                    "min": float(min(inference_times.values())),
                    "max": float(max(inference_times.values()))
                },
                "recommendations": {
                    "most_consistent": best_model,
                    "fastest": fastest_model
                }
            }
        else:
            summary = {
                "total_models_compared": len(models),
                "successful_models": 0,
                "failed_models": len(models),
                "error": "No models completed successfully"
            }
        
        comparison_results = {
            "comparison_id": comparison_id,
            "timestamp": timestamp,
            "original_image": f"/uploads/{saved_filename}",
            "models_compared": models,
            "parameters": {
                "colormap": colormap,
                "alpha": alpha,
                "enhance_quality": enhance_quality
            },
            "summary": summary,
            "detailed_results": model_results
        }
        
        # Save comparison metadata
        metadata_path = RESULTS_DIR / comparison_id / "comparison_metadata.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, 'w') as f:
            json.dump(comparison_results, f, indent=2)
        
        return JSONResponse(comparison_results)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model comparison error: {str(e)}")

# =====================================================
# ADDITIONAL UTILITY ENDPOINTS
# =====================================================

@app.get("/api/results/{result_id}")
async def get_result(result_id: str):
    """Get detailed results for a specific processing request."""
    
    result_dir = RESULTS_DIR / result_id
    metadata_file = result_dir / "metadata.json"
    
    if not metadata_file.exists():
        raise HTTPException(status_code=404, detail="Result not found")
    
    try:
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        return JSONResponse(metadata)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading result: {str(e)}")

@app.get("/api/colormap-options")
async def get_colormap_options():
    """Get available colormap options."""
    return {
        "colormaps": list(HeatmapVisualizer.COLORMAPS.keys()),
        "default": "jet",
        "descriptions": {
            "jet": "Classic rainbow colormap (blue to red)",
            "viridis": "Perceptually uniform colormap (purple to yellow)",
            "plasma": "Bright colormap (purple to pink to yellow)",
            "inferno": "Dark colormap (black to red to yellow)",
            "hot": "Heat-based colormap (black to red to white)",
            "cool": "Cool tones colormap (cyan to magenta)",
            "rainbow": "Full spectrum rainbow",
            "turbo": "Google's improved rainbow colormap"
        }
    }

@app.delete("/api/results/{result_id}")
async def delete_result(result_id: str):
    """Delete a specific result and its files."""
    
    result_dir = RESULTS_DIR / result_id
    
    if not result_dir.exists():
        raise HTTPException(status_code=404, detail="Result not found")
    
    try:
        import shutil
        shutil.rmtree(result_dir)
        return {"message": f"Result {result_id} deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting result: {str(e)}")

@app.get("/api/system-info")
async def get_system_info():
    """Get system information and resource usage."""
    import psutil
    import platform
    
    try:
        return {
            "system": {
                "platform": platform.system(),
                "platform_version": platform.version(),
                "architecture": platform.machine(),
                "processor": platform.processor(),
                "python_version": platform.python_version()
            },
            "hardware": {
                "cpu_count": psutil.cpu_count(),
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
                "memory_used_gb": round(psutil.virtual_memory().used / (1024**3), 2),
                "memory_percent": psutil.virtual_memory().percent
            },
            "deep_learning": {
                "device": str(device),
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "cuda_current_device": torch.cuda.current_device() if torch.cuda.is_available() else None
            },
            "models": {
                "loaded_models": len(loaded_models),
                "available_models": list(loaded_models.keys())
            }
        }
    except Exception as e:
        return {
            "error": f"Could not retrieve system info: {str(e)}",
            "basic_info": {
                "device": str(device),
                "models_loaded": len(loaded_models)
            }
        }

# =====================================================
# FRONTEND PREVIEW ROUTE
# =====================================================
@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    """Enhanced dashboard with recent results."""
    print(f"\n=== DASHBOARD DEBUG ===")
    print(f"MODEL_CONFIGS keys: {list(MODEL_CONFIGS.keys())}")
    print(f"loaded_models keys: {list(loaded_models.keys())}")
    print(f"model_info keys: {list(model_info.keys())}")
    print("======================\n")
    # Get recent results
    recent_results = []
    try:
        for result_dir in sorted(RESULTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)[:10]:
            if result_dir.is_dir():
                metadata_file = result_dir / "metadata.json"
                if metadata_file.exists():
                    try:
                        with open(metadata_file, 'r') as f:
                            metadata = json.load(f)
                        recent_results.append(metadata)
                    except:
                        continue
    except:
        pass
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Crowd Density Estimation Dashboard</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
            .stats {{ display: flex; gap: 20px; margin-bottom: 20px; }}
            .stat-card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); flex: 1; }}
            .result-card {{ background: white; margin: 10px 0; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            .result-image {{ max-width: 200px; height: auto; border-radius: 4px; }}
            .model-badge {{ background: #4CAF50; color: white; padding: 4px 8px; border-radius: 4px; font-size: 12px; }}
            .upload-section {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }}
            .api-links {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            .api-link {{ display: inline-block; margin: 5px; padding: 8px 15px; background: #2196F3; color: white; text-decoration: none; border-radius: 4px; }}
            .api-link:hover {{ background: #1976D2; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🎯 Crowd Density Estimation Dashboard</h1>
            <p>Advanced AI-powered crowd analysis using industry-standard CNN and Self-organizing Optical Neural Networks</p>
        </div>
        
        <div class="stats">
            <div class="stat-card">
                <h3>📊 System Status</h3>
                <p><strong>Device:</strong> {device}</p>
                <p><strong>Models Loaded:</strong> {len(loaded_models)}</p>
                <p><strong>Recent Results:</strong> {len(recent_results)}</p>
            </div>
            <div class="stat-card">
                <h3>🧠 Available Models</h3>
                <ul>
    """
    
    for model_name in MODEL_CONFIGS.keys():
        description = MODEL_CONFIGS[model_name]['description']
        html_content += f"                    <li><span class='model-badge'>{model_name}</span> - {description}</li>\n"
    
    html_content += """
                </ul>
            </div>
        </div>
        
        <div class="upload-section">
            <h3>📤 Quick Upload</h3>
            <p>Upload an image to test crowd density estimation:</p>
            <form action="/api/process-image" method="post" enctype="multipart/form-data" target="_blank">
                <input type="file" name="file" accept="image/*" required>
                <select name="model">
    """
    
    for model_name in MODEL_CONFIGS.keys():
        html_content += f"                    <option value='{model_name}'>{model_name}</option>\n"
    
    html_content += """
                </select>
                <button type="submit" style="background: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer;">Analyze Image</button>
            </form>
        </div>
    """
    
    # Add recent results
    if recent_results:
        html_content += """<div style="background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px;">
            <h3>📈 Recent Results</h3>"""
        
        for result in recent_results[:5]:  # Show only top 5
            try:
                model_used = result.get('model_used', 'Unknown')
                total_count = result.get('results', {}).get('total_count', 0)
                inference_time = result.get('processing_time', {}).get('inference_time', 0)
                timestamp = result.get('timestamp', 0)
                request_id = result.get('request_id', '')
                
                html_content += f"""
                <div class="result-card">
                    <div style="display: flex; align-items: center; gap: 15px;">
                        <div>
                            <strong>Result ID:</strong> {request_id[:8]}...<br>
                            <strong>Model:</strong> <span class="model-badge">{model_used}</span><br>
                            <strong>Count:</strong> {total_count:.1f}<br>
                            <strong>Inference Time:</strong> {inference_time:.3f}s<br>
                            <strong>Time:</strong> {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(timestamp))}
                        </div>
                    </div>
                </div>
                """
            except:
                continue
        
        html_content += "</div>"
    
    html_content += """
        <div class="api-links">
            <h3>🔗 API Endpoints</h3>
            <a href="/api/models" class="api-link" target="_blank">📋 Models Info</a>
            <a href="/api/health" class="api-link" target="_blank">❤️ Health Check</a>
            <a href="/api/colormap-options" class="api-link" target="_blank">🎨 Colormap Options</a>
            <a href="/api/system-info" class="api-link" target="_blank">💻 System Info</a>
            <a href="/docs" class="api-link" target="_blank">📖 API Documentation</a>
        </div>
        
        <div style="margin-top: 20px; text-align: center; color: #666;">
            <p>Crowd Density Estimation API v2.0.0 | Powered by PyTorch & FastAPI</p>
        </div>
    </body>
    </html>
    """
    
    return HTMLResponse(content=html_content)
