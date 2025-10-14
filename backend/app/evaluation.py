import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
import time
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from dataclasses import dataclass
import cv2

@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    mae: float
    mse: float
    rmse: float
    mape: float
    correlation: float
    spearman_correlation: float
    inference_time: float
    model_name: str
    dataset_name: str = "unknown"
    additional_metrics: Dict[str, float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            'mae': self.mae,
            'mse': self.mse,
            'rmse': self.rmse,
            'mape': self.mape,
            'correlation': self.correlation,
            'spearman_correlation': self.spearman_correlation,
            'inference_time': self.inference_time,
            'model_name': self.model_name,
            'dataset_name': self.dataset_name
        }
        if self.additional_metrics:
            result.update(self.additional_metrics)
        return result

class CrowdEstimationMetrics:
    """Comprehensive metrics for crowd estimation evaluation."""
    
    @staticmethod
    def mae(pred: np.ndarray, gt: np.ndarray) -> float:
        """Mean Absolute Error."""
        pred_count = np.sum(pred)
        gt_count = np.sum(gt)
        return abs(pred_count - gt_count)
    
    @staticmethod
    def mse(pred: np.ndarray, gt: np.ndarray) -> float:
        """Mean Squared Error."""
        pred_count = np.sum(pred)
        gt_count = np.sum(gt)
        return (pred_count - gt_count) ** 2
    
    @staticmethod
    def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
        """Root Mean Squared Error."""
        return np.sqrt(CrowdEstimationMetrics.mse(pred, gt))
    
    @staticmethod
    def mape(pred: np.ndarray, gt: np.ndarray, epsilon: float = 1e-8) -> float:
        """Mean Absolute Percentage Error."""
        pred_count = np.sum(pred)
        gt_count = np.sum(gt)
        return abs(pred_count - gt_count) / (gt_count + epsilon) * 100
    
    @staticmethod
    def pixel_wise_mae(pred: np.ndarray, gt: np.ndarray) -> float:
        """Pixel-wise Mean Absolute Error."""
        return np.mean(np.abs(pred - gt))
    
    @staticmethod
    def pixel_wise_mse(pred: np.ndarray, gt: np.ndarray) -> float:
        """Pixel-wise Mean Squared Error."""
        return np.mean((pred - gt) ** 2)
    
    @staticmethod
    def correlation_coefficient(pred: np.ndarray, gt: np.ndarray) -> float:
        """Pearson correlation coefficient between predictions and ground truth."""
        pred_flat = pred.flatten()
        gt_flat = gt.flatten()
        
        if len(np.unique(pred_flat)) <= 1 or len(np.unique(gt_flat)) <= 1:
            return 0.0
        
        corr, _ = pearsonr(pred_flat, gt_flat)
        return corr if not np.isnan(corr) else 0.0
    
    @staticmethod
    def spearman_correlation(pred: np.ndarray, gt: np.ndarray) -> float:
        """Spearman rank correlation coefficient."""
        pred_flat = pred.flatten()
        gt_flat = gt.flatten()
        
        if len(np.unique(pred_flat)) <= 1 or len(np.unique(gt_flat)) <= 1:
            return 0.0
        
        corr, _ = spearmanr(pred_flat, gt_flat)
        return corr if not np.isnan(corr) else 0.0
    
    @staticmethod
    def structural_similarity(pred: np.ndarray, gt: np.ndarray) -> float:
        """Compute structural similarity between density maps."""
        try:
            from skimage.metrics import structural_similarity as ssim
            
            # Normalize to 0-255 range
            pred_norm = cv2.normalize(pred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            gt_norm = cv2.normalize(gt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            
            return ssim(pred_norm, gt_norm)
        except ImportError:
            # Fallback if scikit-image not available
            return CrowdEstimationMetrics.correlation_coefficient(pred, gt)
    
    @staticmethod
    def density_distribution_similarity(pred: np.ndarray, gt: np.ndarray, bins: int = 50) -> float:
        """Compare density distributions using histogram intersection."""
        pred_flat = pred.flatten()
        gt_flat = gt.flatten()
        
        # Create normalized histograms
        max_val = max(pred_flat.max(), gt_flat.max())
        min_val = min(pred_flat.min(), gt_flat.min())
        
        hist_pred, _ = np.histogram(pred_flat, bins=bins, range=(min_val, max_val), density=True)
        hist_gt, _ = np.histogram(gt_flat, bins=bins, range=(min_val, max_val), density=True)
        
        # Histogram intersection
        intersection = np.minimum(hist_pred, hist_gt).sum()
        
        return intersection
    
    @staticmethod
    def compute_all_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        """Compute all available metrics."""
        metrics = {}
        
        try:
            metrics['mae'] = CrowdEstimationMetrics.mae(pred, gt)
            metrics['mse'] = CrowdEstimationMetrics.mse(pred, gt)
            metrics['rmse'] = CrowdEstimationMetrics.rmse(pred, gt)
            metrics['mape'] = CrowdEstimationMetrics.mape(pred, gt)
            metrics['pixel_wise_mae'] = CrowdEstimationMetrics.pixel_wise_mae(pred, gt)
            metrics['pixel_wise_mse'] = CrowdEstimationMetrics.pixel_wise_mse(pred, gt)
            metrics['correlation'] = CrowdEstimationMetrics.correlation_coefficient(pred, gt)
            metrics['spearman_correlation'] = CrowdEstimationMetrics.spearman_correlation(pred, gt)
            metrics['structural_similarity'] = CrowdEstimationMetrics.structural_similarity(pred, gt)
            metrics['density_distribution_similarity'] = CrowdEstimationMetrics.density_distribution_similarity(pred, gt)
        except Exception as e:
            print(f"Error computing metrics: {e}")
            # Return default values if computation fails
            for key in ['mae', 'mse', 'rmse', 'mape', 'pixel_wise_mae', 'pixel_wise_mse', 
                       'correlation', 'spearman_correlation', 'structural_similarity', 
                       'density_distribution_similarity']:
                metrics[key] = 0.0
        
        return metrics

class ModelEvaluator:
    """Comprehensive model evaluation and comparison framework."""
    
    def __init__(self, device: str = 'cpu'):
        self.device = torch.device(device)
        self.results = []
        self.metrics_calculator = CrowdEstimationMetrics()
    
    def evaluate_single_image(self, 
                             model: nn.Module, 
                             image: torch.Tensor, 
                             ground_truth: Optional[np.ndarray] = None,
                             model_name: str = "unknown") -> Tuple[np.ndarray, EvaluationResult]:
        """Evaluate a single image with timing."""
        
        model.eval()
        model.to(self.device)
        image = image.to(self.device)
        
        # Measure inference time
        start_time = time.time()
        
        with torch.no_grad():
            prediction = model(image)
        
        inference_time = time.time() - start_time
        
        # Convert prediction to numpy
        if isinstance(prediction, torch.Tensor):
            pred_np = prediction.cpu().numpy()
            if pred_np.ndim == 4:  # [B, C, H, W]
                pred_np = pred_np[0, 0]  # Take first batch and channel
            elif pred_np.ndim == 3:  # [C, H, W]
                pred_np = pred_np[0]
        else:
            pred_np = np.array(prediction)
        
        # Ensure non-negative values
        pred_np = np.maximum(pred_np, 0)
        
        # Create evaluation result
        if ground_truth is not None:
            metrics = self.metrics_calculator.compute_all_metrics(pred_np, ground_truth)
            result = EvaluationResult(
                mae=metrics['mae'],
                mse=metrics['mse'],
                rmse=metrics['rmse'],
                mape=metrics['mape'],
                correlation=metrics['correlation'],
                spearman_correlation=metrics['spearman_correlation'],
                inference_time=inference_time,
                model_name=model_name,
                additional_metrics={k: v for k, v in metrics.items() 
                                 if k not in ['mae', 'mse', 'rmse', 'mape', 'correlation', 'spearman_correlation']}
            )
        else:
            # No ground truth available
            result = EvaluationResult(
                mae=0.0, mse=0.0, rmse=0.0, mape=0.0,
                correlation=0.0, spearman_correlation=0.0,
                inference_time=inference_time,
                model_name=model_name
            )
        
        return pred_np, result
    
    def evaluate_multiple_models(self,
                                models: Dict[str, nn.Module],
                                images: List[torch.Tensor],
                                ground_truths: Optional[List[np.ndarray]] = None,
                                dataset_name: str = "test_set") -> Dict[str, List[EvaluationResult]]:
        """Evaluate multiple models on multiple images."""
        
        results = {name: [] for name in models.keys()}
        
        for i, image in enumerate(images):
            gt = ground_truths[i] if ground_truths else None
            
            for model_name, model in models.items():
                try:
                    _, result = self.evaluate_single_image(model, image, gt, model_name)
                    result.dataset_name = dataset_name
                    results[model_name].append(result)
                except Exception as e:
                    print(f"Error evaluating {model_name} on image {i}: {e}")
                    # Add dummy result to maintain consistency
                    dummy_result = EvaluationResult(
                        mae=float('inf'), mse=float('inf'), rmse=float('inf'), mape=float('inf'),
                        correlation=0.0, spearman_correlation=0.0,
                        inference_time=0.0, model_name=model_name, dataset_name=dataset_name
                    )
                    results[model_name].append(dummy_result)
        
        return results
    
    def aggregate_results(self, results: Dict[str, List[EvaluationResult]]) -> Dict[str, Dict[str, float]]:
        """Aggregate results across multiple evaluations."""
        
        aggregated = {}
        
        for model_name, model_results in results.items():
            if not model_results:
                continue
                
            # Filter out failed evaluations
            valid_results = [r for r in model_results if r.mae != float('inf')]
            
            if not valid_results:
                aggregated[model_name] = {
                    'mean_mae': float('inf'),
                    'mean_mse': float('inf'),
                    'mean_rmse': float('inf'),
                    'mean_mape': float('inf'),
                    'mean_correlation': 0.0,
                    'mean_inference_time': 0.0,
                    'std_mae': 0.0,
                    'std_mse': 0.0,
                    'count': 0
                }
                continue
            
            # Calculate statistics
            maes = [r.mae for r in valid_results]
            mses = [r.mse for r in valid_results]
            rmses = [r.rmse for r in valid_results]
            mapes = [r.mape for r in valid_results]
            correlations = [r.correlation for r in valid_results]
            inference_times = [r.inference_time for r in valid_results]
            
            aggregated[model_name] = {
                'mean_mae': np.mean(maes),
                'std_mae': np.std(maes),
                'mean_mse': np.mean(mses),
                'std_mse': np.std(mses),
                'mean_rmse': np.mean(rmses),
                'std_rmse': np.std(rmses),
                'mean_mape': np.mean(mapes),
                'std_mape': np.std(mapes),
                'mean_correlation': np.mean(correlations),
                'std_correlation': np.std(correlations),
                'mean_inference_time': np.mean(inference_times),
                'std_inference_time': np.std(inference_times),
                'count': len(valid_results)
            }
            
            # Add additional metrics if available
            if valid_results[0].additional_metrics:
                for metric_name in valid_results[0].additional_metrics.keys():
                    values = [r.additional_metrics[metric_name] for r in valid_results 
                             if r.additional_metrics and metric_name in r.additional_metrics]
                    if values:
                        aggregated[model_name][f'mean_{metric_name}'] = np.mean(values)
                        aggregated[model_name][f'std_{metric_name}'] = np.std(values)
        
        return aggregated
    
    def create_comparison_report(self, 
                               aggregated_results: Dict[str, Dict[str, float]],
                               output_path: Optional[str] = None) -> str:
        """Create a detailed comparison report."""
        
        # Sort models by MAE (lower is better)
        sorted_models = sorted(aggregated_results.items(), 
                             key=lambda x: x[1].get('mean_mae', float('inf')))
        
        report = "# Crowd Estimation Model Comparison Report\n\n"
        report += f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Summary table
        report += "## Performance Summary\n\n"
        report += "| Model | MAE ± std | MSE ± std | RMSE ± std | MAPE ± std | Correlation | Inference Time (s) |\n"
        report += "|-------|-----------|-----------|------------|------------|-------------|--------------------|\n"
        
        for model_name, metrics in sorted_models:
            report += f"| {model_name} | "
            report += f"{metrics.get('mean_mae', 0):.2f} ± {metrics.get('std_mae', 0):.2f} | "
            report += f"{metrics.get('mean_mse', 0):.2f} ± {metrics.get('std_mse', 0):.2f} | "
            report += f"{metrics.get('mean_rmse', 0):.2f} ± {metrics.get('std_rmse', 0):.2f} | "
            report += f"{metrics.get('mean_mape', 0):.2f} ± {metrics.get('std_mape', 0):.2f} | "
            report += f"{metrics.get('mean_correlation', 0):.3f} | "
            report += f"{metrics.get('mean_inference_time', 0):.4f} |\n"
        
        # Detailed analysis
        report += "\n## Detailed Analysis\n\n"
        
        for model_name, metrics in sorted_models:
            report += f"### {model_name}\n\n"
            report += f"- **Count Accuracy (MAE)**: {metrics.get('mean_mae', 0):.2f} ± {metrics.get('std_mae', 0):.2f}\n"
            report += f"- **Squared Error (MSE)**: {metrics.get('mean_mse', 0):.2f} ± {metrics.get('std_mse', 0):.2f}\n"
            report += f"- **Percentage Error (MAPE)**: {metrics.get('mean_mape', 0):.2f}% ± {metrics.get('std_mape', 0):.2f}%\n"
            report += f"- **Correlation**: {metrics.get('mean_correlation', 0):.3f} ± {metrics.get('std_correlation', 0):.3f}\n"
            report += f"- **Average Inference Time**: {metrics.get('mean_inference_time', 0):.4f}s ± {metrics.get('std_inference_time', 0):.4f}s\n"
            report += f"- **Evaluated Images**: {metrics.get('count', 0)}\n\n"
            
            # Additional metrics
            additional_metrics = {k: v for k, v in metrics.items() 
                                if k.startswith('mean_') and k not in ['mean_mae', 'mean_mse', 'mean_rmse', 'mean_mape', 'mean_correlation', 'mean_inference_time']}
            
            if additional_metrics:
                report += "**Additional Metrics:**\n"
                for metric, value in additional_metrics.items():
                    metric_name = metric.replace('mean_', '').replace('_', ' ').title()
                    std_key = metric.replace('mean_', 'std_')
                    std_value = metrics.get(std_key, 0)
                    report += f"- **{metric_name}**: {value:.4f} ± {std_value:.4f}\n"
                report += "\n"
        
        # Recommendations
        report += "## Recommendations\n\n"
        
        if sorted_models:
            best_model = sorted_models[0]
            report += f"- **Best Overall Model**: {best_model[0]} (MAE: {best_model[1].get('mean_mae', 0):.2f})\n"
            
            # Find fastest model
            fastest_model = min(sorted_models, key=lambda x: x[1].get('mean_inference_time', float('inf')))
            report += f"- **Fastest Model**: {fastest_model[0]} ({fastest_model[1].get('mean_inference_time', 0):.4f}s per image)\n"
            
            # Find most accurate model
            most_corr_model = max(sorted_models, key=lambda x: x[1].get('mean_correlation', 0))
            report += f"- **Highest Correlation**: {most_corr_model[0]} (r = {most_corr_model[1].get('mean_correlation', 0):.3f})\n"
        
        if output_path:
            Path(output_path).write_text(report, encoding='utf-8')
            
        return report
    
    def visualize_results(self, 
                         aggregated_results: Dict[str, Dict[str, float]],
                         save_path: Optional[str] = None) -> plt.Figure:
        """Create visualization of model comparison results."""
        
        if not aggregated_results:
            print("No results to visualize")
            return None
        
        # Prepare data for plotting
        models = list(aggregated_results.keys())
        mae_values = [aggregated_results[model].get('mean_mae', 0) for model in models]
        mae_stds = [aggregated_results[model].get('std_mae', 0) for model in models]
        inference_times = [aggregated_results[model].get('mean_inference_time', 0) for model in models]
        correlations = [aggregated_results[model].get('mean_correlation', 0) for model in models]
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # MAE comparison
        bars1 = ax1.bar(models, mae_values, yerr=mae_stds, capsize=5, color='skyblue', alpha=0.7)
        ax1.set_title('Mean Absolute Error (MAE)')
        ax1.set_ylabel('MAE')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars1, mae_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + mae_stds[mae_values.index(value)],
                    f'{value:.2f}', ha='center', va='bottom')
        
        # Inference time comparison
        bars2 = ax2.bar(models, inference_times, color='lightcoral', alpha=0.7)
        ax2.set_title('Inference Time')
        ax2.set_ylabel('Time (seconds)')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, value in zip(bars2, inference_times):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.4f}', ha='center', va='bottom')
        
        # Correlation comparison
        bars3 = ax3.bar(models, correlations, color='lightgreen', alpha=0.7)
        ax3.set_title('Correlation Coefficient')
        ax3.set_ylabel('Correlation')
        ax3.tick_params(axis='x', rotation=45)
        ax3.set_ylim([0, 1])
        
        # Add value labels
        for bar, value in zip(bars3, correlations):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{value:.3f}', ha='center', va='bottom')
        
        # Accuracy vs Speed scatter plot
        ax4.scatter(inference_times, mae_values, s=100, alpha=0.7, c='purple')
        
        for i, model in enumerate(models):
            ax4.annotate(model, (inference_times[i], mae_values[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax4.set_xlabel('Inference Time (seconds)')
        ax4.set_ylabel('MAE')
        ax4.set_title('Accuracy vs Speed Trade-off')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig

def save_evaluation_results(results: Dict[str, Any], 
                           output_path: str) -> None:
    """Save evaluation results to JSON file."""
    
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)

def load_evaluation_results(input_path: str) -> Dict[str, Any]:
    """Load evaluation results from JSON file."""
    
    with open(input_path, 'r') as f:
        return json.load(f)

# Usage example function
def example_usage():
    """Example of how to use the evaluation framework."""
    
    # This is just an example - you would replace with actual models and data
    print("Example usage of evaluation framework:")
    print("1. Import your models")
    print("2. Prepare test images and ground truth (if available)")
    print("3. Create ModelEvaluator instance")
    print("4. Run evaluation")
    print("5. Generate reports and visualizations")
    
    # Example code structure:
    """
    from app.models.cnn_stub import CNNModel
    from app.models.self_onn_stub import SelfONNModel
    
    # Initialize models
    models = {
        'CSRNet': CNNModel(architecture='csrnet'),
        'MCNN': CNNModel(architecture='mcnn'),
        'Self-ONN': SelfONNModel(backbone_type='optical')
    }
    
    # Initialize evaluator
    evaluator = ModelEvaluator(device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Run evaluation
    results = evaluator.evaluate_multiple_models(models, test_images, ground_truths)
    
    # Aggregate and analyze
    aggregated = evaluator.aggregate_results(results)
    
    # Generate report
    report = evaluator.create_comparison_report(aggregated)
    print(report)
    
    # Create visualizations
    fig = evaluator.visualize_results(aggregated, save_path='comparison.png')
    plt.show()
    """

if __name__ == "__main__":
    example_usage()