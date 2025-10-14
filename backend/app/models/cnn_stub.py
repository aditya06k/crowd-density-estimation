"""
Real industry-standard CNN models for crowd estimation
Replace backend/app/models/cnn_stub.py with this
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple, Dict, Optional

# =====================================================
# CSRNet - Congested Scene Recognition Network
# Paper: https://arxiv.org/abs/1802.10062
# =====================================================

class CSRNet(nn.Module):
    """
    CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes.
    This is the standard architecture used for crowd density estimation.
    """
    
    def __init__(self, pretrained: bool = True):
        super(CSRNet, self).__init__()
        
        # Load VGG16 backbone
        vgg16 = models.vgg16_bn(weights='VGG16_BN_Weights.DEFAULT' if pretrained else None)
        
        # Extract first 10 layers (up to conv3_3) - front end
        self.frontend = nn.Sequential(*list(vgg16.features.children())[:10])
        
        # Dilated convolutions (back end) - replaces pooling with dilation
        self.backend = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            self.make_layers([512, 512, 512], dilation=2),
            self.make_layers([256, 128, 64], dilation=2)
        )
        
        # Output layer - generates density map
        self.output_layer = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU(inplace=True)
        )
    
    def make_layers(self, cfg, dilation=False, batch_norm=True):
        """Create convolutional layers with optional dilation."""
        layers = []
        in_channels = 512
        
        for out_channels in cfg:
            if batch_norm:
                layers += [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, dilation=dilation,
                             padding=dilation if dilation else 1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                ]
            else:
                layers += [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, dilation=dilation,
                             padding=dilation if dilation else 1),
                    nn.ReLU(inplace=True)
                ]
            in_channels = out_channels
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """Forward pass."""
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'architecture': 'CSRNet',
            'description': 'Congested Scene Recognition Network with VGG-16 backbone',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_size': (3, 512, 512),
            'output_size': (1, None, None)
        }


# =====================================================
# MCNN - Multi-Column Convolutional Neural Network
# Paper: https://arxiv.org/abs/1602.01783
# =====================================================

class MCNN(nn.Module):
    """
    Multi-Column CNN for single image crowd counting.
    Uses three columns with different receptive field sizes.
    """
    
    def __init__(self, pretrained: bool = False):
        super(MCNN, self).__init__()
        
        # Column 1: Small filters (7x7)
        self.column1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 16, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=7, padding=3),
            nn.ReLU(inplace=True)
        )
        
        # Column 2: Medium filters (5x5)
        self.column2 = nn.Sequential(
            nn.Conv2d(3, 20, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(20, 40, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(40, 20, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(20, 10, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        
        # Column 3: Large filters (3x3)
        self.column3 = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(48, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 12, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Merge and output
        self.merge = nn.Sequential(
            nn.Conv2d(8 + 10 + 12, 1, kernel_size=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """Forward pass through three columns."""
        col1 = self.column1(x)
        col2 = self.column2(x)
        col3 = self.column3(x)
        
        # Concatenate columns
        merged = torch.cat([col1, col2, col3], dim=1)
        
        # Generate density map
        density = self.merge(merged)
        return density
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'architecture': 'MCNN',
            'description': 'Multi-Column CNN with three columns of different scales',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_size': (3, 512, 512),
            'output_size': (1, None, None)
        }


# =====================================================
# SANet - Scale Aggregation Network
# Paper: https://arxiv.org/abs/1808.07036
# =====================================================

class SANet(nn.Module):
    """
    Scale Aggregation Network with attention mechanism for crowd counting.
    Adaptively aggregates multi-scale features.
    """
    
    def __init__(self, pretrained: bool = True):
        super(SANet, self).__init__()
        
        # Load ResNet50 backbone
        resnet = models.resnet50(weights='ResNet50_Weights.DEFAULT' if pretrained else None)
        
        # Extract layers
        self.layer1 = nn.Sequential(*list(resnet.children())[:5])  # Up to layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # Scale aggregation module
        self.scale1_branch = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )
        
        self.scale2_branch = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )
        
        self.scale3_branch = nn.Sequential(
            nn.Conv2d(1024, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )
        
        self.scale4_branch = nn.Sequential(
            nn.Conv2d(2048, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )
    
    def forward(self, x):
        """Forward pass with multi-scale aggregation."""
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        
        # Generate density maps at different scales
        d1 = self.scale1_branch(x2)
        d2 = self.scale2_branch(x3)
        d3 = self.scale3_branch(x4)
        
        # Upsample to original scale and aggregate
        d1_up = F.interpolate(d1, size=x.shape[-2:], mode='bilinear', align_corners=False)
        d2_up = F.interpolate(d2, size=x.shape[-2:], mode='bilinear', align_corners=False)
        d3_up = F.interpolate(d3, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        # Average aggregation
        density = (d1_up + d2_up + d3_up) / 3.0
        
        return density
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'architecture': 'SANet',
            'description': 'Scale Aggregation Network with multi-scale feature extraction',
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'input_size': (3, 512, 512),
            'output_size': (1, None, None)
        }


# =====================================================
# Model Factory
# =====================================================

class CNNModel:
    """Factory class to load different CNN models."""
    
    MODELS = {
        'csrnet': CSRNet,
        'mcnn': MCNN,
        'sanet': SANet
    }
    
    def __new__(cls, architecture: str, pretrained: bool = True):
        if architecture not in cls.MODELS:
            raise ValueError(f"Unknown architecture: {architecture}. Available: {list(cls.MODELS.keys())}")
        
        model_class = cls.MODELS[architecture]
        return model_class(pretrained=pretrained)