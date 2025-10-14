import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
from typing import Union, Tuple, Optional, List, Dict
import torchvision.transforms as transforms
import random
from scipy import ndimage
from skimage import filters, exposure, segmentation

# ====================================================================
# PREPROCESSING UTILITIES
# ====================================================================

class LowResolutionEnhancer:
    """Enhanced preprocessing for low-resolution camera inputs."""
    
    def __init__(self, target_size: Tuple[int, int] = (512, 512)):
        self.target_size = target_size
        
    def enhance_image_quality(self, image: Image.Image) -> Image.Image:
        """Apply multiple enhancement techniques for low-res images."""
        # Convert to numpy for processing
        img_array = np.array(image)
        
        # 1. Noise reduction
        img_array = cv2.bilateralFilter(img_array, 9, 75, 75)
        
        # 2. Contrast enhancement using CLAHE
        if len(img_array.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            lab[:,:,0] = clahe.apply(lab[:,:,0])
            img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            img_array = clahe.apply(img_array)
        
        # 3. Sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(img_array, -1, kernel)
        img_array = cv2.addWeighted(img_array, 0.7, sharpened, 0.3, 0)
        
        return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))
    
    def super_resolution_upscale(self, image: Image.Image, scale_factor: int = 2) -> Image.Image:
        """Simple super-resolution using bicubic interpolation with sharpening."""
        # Get original size
        w, h = image.size
        
        # Upscale
        upscaled = image.resize((w * scale_factor, h * scale_factor), Image.BICUBIC)
        
        # Apply unsharp mask for better detail
        enhancer = ImageEnhance.Sharpness(upscaled)
        upscaled = enhancer.enhance(1.5)
        
        return upscaled
    
    def adaptive_histogram_equalization(self, image: Image.Image) -> Image.Image:
        """Apply adaptive histogram equalization."""
        img_array = np.array(image)
        
        if len(img_array.shape) == 3:
            # Process each channel separately
            equalized = np.zeros_like(img_array)
            for i in range(3):
                equalized[:,:,i] = exposure.equalize_adapthist(
                    img_array[:,:,i], clip_limit=0.03
                ) * 255
        else:
            equalized = exposure.equalize_adapthist(img_array, clip_limit=0.03) * 255
        
        return Image.fromarray(equalized.astype(np.uint8))

def preprocess_for_crowd_estimation(image: Image.Image, 
                                  size: Tuple[int, int] = (512, 512),
                                  enhance_quality: bool = True,
                                  normalize: bool = True) -> torch.Tensor:
    """Comprehensive preprocessing for crowd estimation."""
    
    # Enhance image quality for low-resolution inputs
    if enhance_quality:
        enhancer = LowResolutionEnhancer(target_size=size)
        
        # If image is very small, upscale first
        if min(image.size) < 256:
            image = enhancer.super_resolution_upscale(image, scale_factor=2)
        
        # Apply quality enhancements
        image = enhancer.enhance_image_quality(image)
        image = enhancer.adaptive_histogram_equalization(image)
    
    # Resize to target size
    image = image.resize(size, Image.LANCZOS)
    
    # Convert to tensor
    img_array = np.array(image).astype(np.float32)
    
    # Handle grayscale images
    if img_array.ndim == 2:
        img_array = np.stack([img_array, img_array, img_array], axis=-1)
    
    # Normalize
    if normalize:
        # Use ImageNet statistics for pretrained models
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_array = (img_array / 255.0 - mean) / std
    else:
        img_array = img_array / 255.0
    
    # Convert to tensor [C, H, W]
    tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    
    return tensor

def preprocess_pil(image: Image.Image, size=(512, 512)) -> torch.Tensor:
    """Legacy function - now uses enhanced preprocessing."""
    return preprocess_for_crowd_estimation(image, size=size)

# ====================================================================
# DATA AUGMENTATION
# ====================================================================

class CrowdAugmentation:
    """Specialized augmentation techniques for crowd estimation."""
    
    def __init__(self, probability: float = 0.5):
        self.probability = probability
        
    def random_crowd_cutout(self, image: torch.Tensor, density_map: torch.Tensor, 
                           max_holes: int = 3, hole_size_range: Tuple[int, int] = (20, 80)) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly cut out regions to simulate occlusions."""
        if random.random() > self.probability:
            return image, density_map
        
        _, _, h, w = image.shape
        num_holes = random.randint(1, max_holes)
        
        for _ in range(num_holes):
            hole_size = random.randint(hole_size_range[0], hole_size_range[1])
            x = random.randint(0, w - hole_size)
            y = random.randint(0, h - hole_size)
            
            # Cut out from image
            image[:, :, y:y+hole_size, x:x+hole_size] = 0
            
            # Reduce density in cut-out region
            if density_map is not None:
                density_map[:, :, y:y+hole_size, x:x+hole_size] *= 0.1
        
        return image, density_map
    
    def crowd_aware_mixup(self, image1: torch.Tensor, density1: torch.Tensor,
                         image2: torch.Tensor, density2: torch.Tensor, 
                         alpha: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mix two images and their density maps."""
        if random.random() > self.probability:
            return image1, density1
        
        lam = np.random.beta(alpha, alpha)
        mixed_image = lam * image1 + (1 - lam) * image2
        mixed_density = lam * density1 + (1 - lam) * density2
        
        return mixed_image, mixed_density
    
    def perspective_transform(self, image: torch.Tensor, density_map: torch.Tensor,
                             strength: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply random perspective transformation."""
        if random.random() > self.probability:
            return image, density_map
        
        # Convert to numpy for cv2 operations
        img_np = image.squeeze(0).permute(1, 2, 0).numpy()
        density_np = density_map.squeeze(0).squeeze(0).numpy() if density_map is not None else None
        
        h, w = img_np.shape[:2]
        
        # Define perspective transformation points
        pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        
        # Random perturbations
        dx = strength * w
        dy = strength * h
        
        pts2 = pts1 + np.random.uniform(-1, 1, pts1.shape) * [[dx, dy], [dx, dy], [dx, dy], [dx, dy]]
        
        # Apply transformation
        M = cv2.getPerspectiveTransform(pts1, pts2)
        
        img_transformed = cv2.warpPerspective(img_np, M, (w, h))
        
        # Transform density map if provided
        if density_np is not None:
            density_transformed = cv2.warpPerspective(density_np, M, (w, h))
            density_map = torch.from_numpy(density_transformed).unsqueeze(0).unsqueeze(0)
        
        image = torch.from_numpy(img_transformed).permute(2, 0, 1).unsqueeze(0)
        
        return image, density_map

def get_crowd_transforms(training: bool = True, size: Tuple[int, int] = (512, 512)):
    """Get transformation pipeline for crowd estimation."""
    
    if training:
        return transforms.Compose([
            transforms.Resize(size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomRotation(degrees=10),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

# ====================================================================
# ENHANCED HEATMAP VISUALIZATION
# ====================================================================

class HeatmapVisualizer:
    """Advanced heatmap visualization with multiple options."""
    
    COLORMAPS = {
        'jet': cv2.COLORMAP_JET,
        'viridis': cv2.COLORMAP_VIRIDIS,
        'plasma': cv2.COLORMAP_PLASMA,
        'inferno': cv2.COLORMAP_INFERNO,
        'hot': cv2.COLORMAP_HOT,
        'cool': cv2.COLORMAP_COOL,
        'rainbow': cv2.COLORMAP_RAINBOW,
        'turbo': cv2.COLORMAP_TURBO
    }
    
    def __init__(self, colormap: str = 'jet'):
        self.colormap = self.COLORMAPS.get(colormap, cv2.COLORMAP_JET)
    
    def create_density_heatmap(self, density_map: np.ndarray, 
                              normalize: bool = True,
                              apply_gaussian: bool = True,
                              sigma: float = 1.0) -> np.ndarray:
        """Create enhanced density heatmap."""
        
        # Ensure 2D
        if density_map.ndim != 2:
            density_map = np.squeeze(density_map)
        
        # Apply Gaussian smoothing for better visualization
        if apply_gaussian:
            density_map = ndimage.gaussian_filter(density_map, sigma=sigma)
        
        # Normalize
        if normalize:
            if density_map.max() > density_map.min():
                density_map = (density_map - density_map.min()) / (density_map.max() - density_map.min())
        
        # Convert to 8-bit
        heatmap_8bit = (density_map * 255).astype(np.uint8)
        
        # Apply colormap
        colored_heatmap = cv2.applyColorMap(heatmap_8bit, self.colormap)
        
        # Convert BGR to RGB
        return cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
    
    def create_contour_overlay(self, density_map: np.ndarray, 
                              original_image: np.ndarray,
                              num_contours: int = 5,
                              alpha: float = 0.7) -> np.ndarray:
        """Create contour overlay visualization."""
        
        # Ensure 2D density map
        if density_map.ndim != 2:
            density_map = np.squeeze(density_map)
        
        # Normalize density map
        density_normalized = cv2.normalize(density_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(density_normalized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create overlay
        overlay = original_image.copy()
        
        # Draw contours with different colors based on density levels
        colors = [(255, 0, 0), (255, 165, 0), (255, 255, 0), (0, 255, 0), (0, 0, 255)]
        
        for i, contour in enumerate(contours[:num_contours]):
            color = colors[i % len(colors)]
            cv2.drawContours(overlay, [contour], -1, color, 2)
        
        # Blend with original
        result = cv2.addWeighted(original_image, 1-alpha, overlay, alpha, 0)
        
        return result
    
    def create_statistical_overlay(self, density_map: np.ndarray,
                                 original_image: np.ndarray,
                                 show_count: bool = True,
                                 show_hotspots: bool = True) -> Tuple[np.ndarray, Dict]:
        """Create overlay with statistical information."""
        
        if density_map.ndim != 2:
            density_map = np.squeeze(density_map)
        
        result = original_image.copy()
        stats = {}
        
        # Calculate statistics
        total_count = int(np.sum(density_map))
        max_density = float(np.max(density_map))
        mean_density = float(np.mean(density_map))
        
        stats.update({
            'total_count': total_count,
            'max_density': max_density,
            'mean_density': mean_density
        })
        
        # Find hotspots (local maxima)
        if show_hotspots:
            from scipy.ndimage import maximum_filter
            local_maxima = maximum_filter(density_map, size=20) == density_map
            local_maxima[density_map < 0.3 * max_density] = False
            
            # Mark hotspots
            hotspot_coords = np.where(local_maxima)
            for y, x in zip(hotspot_coords[0], hotspot_coords[1]):
                cv2.circle(result, (x, y), 10, (255, 0, 0), -1)
            
            stats['num_hotspots'] = len(hotspot_coords[0])
        
        # Add text overlay
        if show_count:
            font = cv2.FONT_HERSHEY_SIMPLEX
            text = f"Estimated Count: {total_count}"
            cv2.putText(result, text, (10, 30), font, 1, (255, 255, 255), 2)
            
            text2 = f"Max Density: {max_density:.2f}"
            cv2.putText(result, text2, (10, 60), font, 0.7, (255, 255, 255), 2)
        
        return result, stats

def create_comprehensive_visualization(original_image: Union[Image.Image, np.ndarray],
                                     density_map: np.ndarray,
                                     colormap: str = 'jet',
                                     alpha: float = 0.6,
                                     show_contours: bool = True,
                                     show_statistics: bool = True) -> Tuple[Image.Image, Dict]:
    """Create comprehensive visualization with multiple overlays."""
    
    # Convert original image to numpy array
    if isinstance(original_image, Image.Image):
        original = np.array(original_image)
    else:
        original = original_image.copy()
    
    # Ensure proper format
    if original.dtype != np.uint8:
        if original.max() <= 1.0:
            original = (original * 255).astype(np.uint8)
        else:
            original = np.clip(original, 0, 255).astype(np.uint8)
    
    # Initialize visualizer
    visualizer = HeatmapVisualizer(colormap=colormap)
    
    # Resize density map to match original image
    h_orig, w_orig = original.shape[:2]
    if density_map.shape != (h_orig, w_orig):
        density_map_resized = cv2.resize(density_map, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    else:
        density_map_resized = density_map.copy()
    
    # Create basic heatmap
    heatmap = visualizer.create_density_heatmap(density_map_resized)
    
    # Blend with original image
    blended = cv2.addWeighted(original, 1.0 - alpha, heatmap, alpha, 0)
    
    stats = {}
    
    # Add contours if requested
    if show_contours:
        blended = visualizer.create_contour_overlay(
            density_map_resized, blended, num_contours=3, alpha=0.3
        )
    
    # Add statistical information if requested
    if show_statistics:
        blended, stats = visualizer.create_statistical_overlay(
            density_map_resized, blended, show_count=True, show_hotspots=True
        )
    
    # Convert back to PIL Image
    result_pil = Image.fromarray(blended)
    
    return result_pil, stats

def density_to_heatmap_overlay(original_image: Union[Image.Image, np.ndarray],
                               density_map: np.ndarray,
                               alpha: float = 0.5,
                               colormap: str = 'jet') -> Image.Image:
    """Enhanced version of the original function with more options."""
    
    result, _ = create_comprehensive_visualization(
        original_image=original_image,
        density_map=density_map,
        colormap=colormap,
        alpha=alpha,
        show_contours=False,
        show_statistics=False
    )
    
    return result
