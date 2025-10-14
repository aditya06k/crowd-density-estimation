"""
ShanghaiTech dataset loader and training pipeline for crowd estimation
Save as: backend/app/training.py
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from pathlib import Path
import json
from typing import Tuple, Dict, List, Optional
import matplotlib.pyplot as plt
from PIL import Image
import scipy.io as sio
from scipy import ndimage
import os

# =====================================================
# ShanghaiTech Dataset Loader
# =====================================================

class ShanghaiTechDataset(Dataset):
    """
    ShanghaiTech dataset for crowd counting.
    """
    
    def __init__(self, root_dir: str, part: str = 'A', split: str = 'train',
                 image_size: Tuple[int, int] = (512, 512), 
                 sigma: float = 15.0, use_synthetic: bool = False):
        """
        Args:
            root_dir: Path to ShanghaiTech dataset
            part: 'A' or 'B' (different crowd densities)
            split: 'train' or 'test'
            image_size: Target image size
            sigma: Gaussian kernel sigma for density map generation
            use_synthetic: Generate synthetic density maps if ground truth unavailable
        """
        self.root_dir = Path(root_dir)
        self.part = part
        self.split = split
        self.image_size = image_size
        self.sigma = sigma
        self.use_synthetic = use_synthetic
        
        # Build paths
        self.data_dir = self.root_dir / f'part_{part}' / f'{split}_data'
        self.image_dir = self.data_dir / 'images'
        self.gt_dir = self.data_dir / 'ground_truth'
        
        # Get image list
        self.image_files = sorted(list(self.image_dir.glob('*.jpg')))
        
        if not self.image_files:
            raise FileNotFoundError(f"No images found in {self.image_dir}")
        
        print(f"Found {len(self.image_files)} images in {self.image_dir}")
    
    def _load_ground_truth(self, gt_file: Path) -> np.ndarray:
        """Load ground truth density map or crowd positions."""
        if gt_file.suffix == '.mat':
            try:
                data = sio.loadmat(str(gt_file))
                keys = [k for k in data.keys() if not k.startswith('__')]
                
                if 'image_info' in data:
                    image_info = data['image_info'][0][0]
                    locations = image_info[0]
                elif 'annotation' in data:
                    locations = data['annotation'][0]
                else:
                    locations = data[keys[0]] if keys else np.array([])
                
                return locations
            except Exception as e:
                print(f"Error loading {gt_file}: {e}")
                return np.array([])
        
        return np.array([])
    
    def _generate_density_map(self, locations: np.ndarray, 
                             image_shape: Tuple[int, int]) -> np.ndarray:
        """Generate density map from crowd locations using Gaussian."""
        h, w = image_shape
        density = np.zeros((h, w), dtype=np.float32)
        
        if len(locations) == 0:
            return density
        
        if locations.ndim == 1:
            locations = locations.reshape(-1, 2)
        
        for loc in locations:
            x, y = int(loc[0]), int(loc[1])
            x = np.clip(x, 0, w - 1)
            y = np.clip(y, 0, h - 1)
            
            size = int(2 * self.sigma)
            y1 = max(0, y - size)
            y2 = min(h, y + size + 1)
            x1 = max(0, x - size)
            x2 = min(w, x + size + 1)
            
            yy, xx = np.meshgrid(np.arange(y1, y2), np.arange(x1, x2), indexing='ij')
            kernel = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * self.sigma ** 2))
            
            density[y1:y2, x1:x2] += kernel
        
        return density
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx) -> Dict:
        """Get image and corresponding density map."""
        img_file = self.image_files[idx]
        
        # Load image
        image = Image.open(img_file).convert('RGB')
        original_size = image.size
        
        # Load ground truth
        gt_file = self.gt_dir / (img_file.stem + '.mat')
        
        if gt_file.exists():
            locations = self._load_ground_truth(gt_file)
            density = self._generate_density_map(locations, (image.height, image.width))
        else:
            if self.use_synthetic:
                density = np.random.rand(image.height, image.width) * 0.1
            else:
                density = np.zeros((image.height, image.width), dtype=np.float32)
        
        # Resize image and density map
        image_resized = image.resize(self.image_size, Image.LANCZOS)
        density_resized = cv2.resize(density, self.image_size, interpolation=cv2.INTER_LINEAR)
        
        # Convert to tensors
        image_tensor = torch.from_numpy(np.array(image_resized)).permute(2, 0, 1).float() / 255.0
        density_tensor = torch.from_numpy(density_resized).unsqueeze(0).float()
        
        # Normalize image
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        
        return {
            'image': image_tensor,
            'density': density_tensor,
            'filename': img_file.name,
            'original_size': original_size
        }


# =====================================================
# Training Pipeline
# =====================================================

class CrowdTrainer:
    """Complete training pipeline for crowd estimation models."""
    
    def __init__(self, model: nn.Module, device: str = 'cuda', learning_rate: float = 1e-4,
                 weight_decay: float = 1e-5):
        self.model = model.to(device)
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, 
                                   weight_decay=weight_decay)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.1, patience=10, verbose=True
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(self.device)
            densities = batch['density'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(images)
            
            # Loss
            loss = self.criterion(predictions, densities)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 5 == 0:
                print(f"  Batch {batch_idx + 1}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device)
                densities = batch['density'].to(self.device)
                
                predictions = self.model(images)
                loss = self.criterion(predictions, densities)
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(val_loader)
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              epochs: int = 100, save_dir: str = './checkpoints') -> Dict:
        """Train the model."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                checkpoint_path = Path(save_dir) / 'best_model.pth'
                torch.save({
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'best_val_loss': self.best_val_loss
                }, checkpoint_path)
                print(f"  ✓ Best model saved to {checkpoint_path}")
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }
    
    def plot_training_history(self, save_path: str = './training_history.png'):
        """Plot training and validation losses."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss', marker='o')
        plt.plot(self.val_losses, label='Validation Loss', marker='s')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('Training History')
        plt.legend()
        plt.grid(True)
        plt.savefig(save_path)
        plt.close()
        print(f"✓ Training history saved to {save_path}")


# =====================================================
# Inference Pipeline
# =====================================================

class InferencePipeline:
    """Inference pipeline for crowd estimation."""
    
    def __init__(self, model_path: str, model, device: str = 'cuda'):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
    
    def predict_single_image(self, image_path: str, 
                            output_dir: str = './predictions') -> Dict:
        """Predict crowd density for a single image."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_resized = image.resize((512, 512), Image.LANCZOS)
        
        image_tensor = torch.from_numpy(np.array(image_resized)).permute(2, 0, 1).float() / 255.0
        
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_tensor = (image_tensor - mean) / std
        
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            density_map = self.model(image_tensor)
        
        density_np = density_map.cpu().squeeze().numpy()
        
        return {
            'total_count': float(np.sum(density_np)),
            'max_density': float(np.max(density_np)),
            'mean_density': float(np.mean(density_np)),
            'density_map': density_np,
            'image_path': image_path
        }