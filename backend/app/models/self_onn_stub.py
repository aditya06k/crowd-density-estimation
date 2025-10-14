import torch
import torch.nn as nn

class SelfONN(nn.Module):
    """Self-Organizing Optical Neural Network"""
    def __init__(self, backbone_type: str = 'optical', adaptation_rate: float = 0.01, pretrained: bool = True):
        super().__init__()
        
        self.feature_extractor = nn.Sequential(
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
        
        self.optical_layer = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.Tanh(),
        )
        
        self.density_head = nn.Sequential(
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
        x = self.feature_extractor(x)
        x = self.optical_layer(x)
        x = self.density_head(x)
        return x
    
    def get_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        return {
            'architecture': 'Self-ONN',
            'description': 'Self-Organizing Optical Neural Network',
            'total_parameters': total_params,
            'trainable_parameters': total_params
        }

class SelfONNModel:
    """Factory for Self-ONN models"""
    def __new__(cls, backbone_type: str = 'optical', adaptation_rate: float = 0.01, pretrained: bool = True):
        return SelfONN(backbone_type=backbone_type, adaptation_rate=adaptation_rate, pretrained=pretrained)