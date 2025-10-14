# 🎯 Advanced Crowd Density Estimation System

> Industry-standard CNN and Self-organizing Optical Neural Network (ONN) for crowd estimation via low-resolution cameras with comprehensive heatmap visualization.

## 🌟 Features

### 🧠 Advanced AI Models
- **CSRNet**: Congested Scene Recognition Network with VGG-16 backbone
- **MCNN**: Multi-Column CNN with different receptive field sizes
- **DenseNet**: Dense Convolutional Network for crowd estimation
- **SANet**: Scale Aggregation Network with attention mechanism
- **Self-ONN (Optical)**: Pure optical processing with self-organization
- **Self-ONN (Hybrid)**: CNN-optical hybrid architecture

### 📊 Enhanced Visualization
- Multiple colormap options (Jet, Viridis, Plasma, Inferno, etc.)
- Contour overlays and statistical information
- Hotspot detection and crowd count estimation
- Real-time heatmap generation with customizable parameters

### 🔧 Comprehensive API
- Single image processing with detailed analysis
- Batch processing for multiple images
- Model comparison and benchmarking
- Real-time performance metrics
- RESTful API with OpenAPI documentation

### 🎨 Advanced Preprocessing
- Low-resolution image enhancement
- Adaptive histogram equalization
- Noise reduction and sharpening
- Super-resolution upscaling

## 🚀 Quick Start

### Prerequisites
- Python 3.8+ 
- CUDA-capable GPU (optional, but recommended)
- 8GB+ RAM for model loading

### 1. Setup Environment

**Windows:**
```powershell
# Clone repository
git clone <your-repo-url>
cd crowd_density_project

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r backend/app/requirements.txt
```

**Linux/Mac:**
```bash
# Clone repository
git clone <your-repo-url>
cd crowd_density_project

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r backend/app/requirements.txt
```

### 2. Run the API Server

```bash
# Start the FastAPI server
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Access the Dashboard

Open your browser and navigate to:
- **Dashboard**: http://localhost:8000/dashboard
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/api/health

## 📖 API Usage

### Single Image Processing

```bash
curl -X POST "http://localhost:8000/api/process-image" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_image.jpg" \
  -F "model=csrnet" \
  -F "colormap=jet" \
  -F "alpha=0.6" \
  -F "show_contours=true" \
  -F "show_statistics=true" \
  -F "enhance_quality=true"
```

### Model Comparison

```bash
curl -X POST "http://localhost:8000/api/compare-models" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_image.jpg" \
  -F "models=csrnet" \
  -F "models=mcnn" \
  -F "models=self-onn-optical" \
  -F "colormap=viridis" \
  -F "alpha=0.7"
```

### Batch Processing

```bash
curl -X POST "http://localhost:8000/api/batch-process" \
  -H "Content-Type: multipart/form-data" \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg" \
  -F "models=csrnet" \
  -F "models=sanet"
```

## 🎛️ Available Models

| Model | Description | Best For | Speed |
|-------|-------------|----------|---------|
| **CSRNet** | VGG-16 + dilated convolutions | Dense crowds | Medium |
| **MCNN** | Multi-column architecture | Variable density | Fast |
| **DenseNet** | Dense connections | High accuracy | Slow |
| **SANet** | Scale aggregation + attention | Multi-scale crowds | Medium |
| **Self-ONN (Optical)** | Pure optical processing | Novel approach | Fast |
| **Self-ONN (Hybrid)** | CNN + optical fusion | Best of both worlds | Medium |

## 🎨 Colormap Options

- **jet**: Classic rainbow (blue → red)
- **viridis**: Perceptually uniform (purple → yellow)
- **plasma**: Bright colors (purple → pink → yellow)
- **inferno**: Dark theme (black → red → yellow)
- **hot**: Heat-based (black → red → white)
- **turbo**: Improved rainbow colormap

## 🔧 Model Training

### Training a New Model

```python
from backend.app.training import CrowdTrainer, TrainingConfig, CrowdDataset
from torch.utils.data import random_split

# Prepare your dataset
image_paths = [...] # List of image paths
count_labels = [...] # Corresponding crowd counts

# Create dataset
dataset = CrowdDataset(
    image_paths=image_paths,
    count_labels=count_labels,
    image_size=(512, 512),
    synthetic_density=True  # Generate density maps from counts
)

# Split dataset
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Configure training
config = TrainingConfig(
    model_type='csrnet',  # or 'mcnn', 'sanet', 'self-onn'
    batch_size=4,
    num_epochs=100,
    learning_rate=1e-4,
    image_size=(512, 512),
    save_dir='./checkpoints',
    early_stopping=True,
    patience=20
)

# Train model
trainer = CrowdTrainer(config)
history = trainer.train(train_dataset, val_dataset)

# Plot training history
trainer.plot_training_history(save_path='./training_history.png')
```

### Loading Trained Models

```python
from backend.app.training import InferencePipeline

# Load trained model
pipeline = InferencePipeline('path/to/your/model.pth')

# Predict on single image
result = pipeline.predict_single_image(
    'path/to/image.jpg',
    output_dir='./predictions',
    visualize=True,
    colormap='viridis'
)

print(f"Estimated count: {result['total_count']}")
print(f"Max density: {result['max_density']}")
```

## 📊 Evaluation & Metrics

```python
from backend.app.evaluation import ModelEvaluator

# Initialize evaluator
evaluator = ModelEvaluator(device='cuda')

# Compare multiple models
models = {
    'CSRNet': your_csrnet_model,
    'MCNN': your_mcnn_model,
    'Self-ONN': your_onn_model
}

# Run evaluation
results = evaluator.evaluate_multiple_models(
    models=models,
    images=test_images,
    ground_truths=ground_truth_density_maps
)

# Generate comparison report
aggregated = evaluator.aggregate_results(results)
report = evaluator.create_comparison_report(aggregated)
print(report)

# Create visualization
fig = evaluator.visualize_results(aggregated, save_path='comparison.png')
```

## 📈 Performance Metrics

- **MAE (Mean Absolute Error)**: Average absolute difference in count
- **MSE (Mean Squared Error)**: Average squared difference in count  
- **RMSE (Root Mean Squared Error)**: Square root of MSE
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error
- **Correlation**: Pearson correlation coefficient
- **Inference Time**: Processing time per image

## 🏗️ Architecture Overview

```
crowd_density_project/
├── backend/
│   └── app/
│       ├── main.py              # FastAPI application
│       ├── models/
│       │   ├── cnn_stub.py      # CNN architectures
│       │   └── self_onn_stub.py # Self-organizing ONN
│       ├── utils.py             # Preprocessing & visualization
│       ├── training.py          # Training pipeline
│       ├── evaluation.py        # Metrics & evaluation
│       └── requirements.txt     # Dependencies
├── frontend/                    # React frontend (optional)
├── docker-compose.yml           # Docker setup
└── README.md                    # This file
```

## 🔬 Research Applications

### Datasets Compatibility
- **ShanghaiTech Part A/B**: High-density crowd scenes
- **UCF_CC_50**: Challenging crowd counting scenarios  
- **WorldExpo'10**: Multi-scene crowd analysis
- **Custom datasets**: Support for any labeled crowd images

### Evaluation Protocols
- Cross-validation with industry-standard metrics
- Ablation studies on resolution, augmentation, architecture
- Computational efficiency analysis
- Real-time performance benchmarking

## 🚀 Production Deployment

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build -d

# Scale for production
docker-compose up --scale backend=3 -d
```

### Environment Variables

Create a `.env` file:

```env
# Model settings
DEFAULT_MODEL=csrnet
MAX_IMAGE_SIZE=2048
MAX_BATCH_SIZE=10

# Performance
CUDA_VISIBLE_DEVICES=0
TORCH_NUM_THREADS=4

# API settings
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **CSRNet**: [Congested Scene Recognition](https://arxiv.org/abs/1802.10062)
- **MCNN**: [Multi-column Convolutional Neural Network](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Zhang_Single-Image_Crowd_Counting_CVPR_2016_paper.pdf)
- **SANet**: [Scale Aggregation Network](https://arxiv.org/abs/1808.07036)
- **Self-organizing Neural Networks**: Kohonen SOM principles
- **Optical Neural Networks**: Emerging photonic computing paradigms

## 📞 Support

For questions, issues, or contributions:
- 📧 Email: your.email@domain.com
- 🐛 Issues: [GitHub Issues](https://github.com/your-repo/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/your-repo/discussions)

---

**Made with ❤️ for crowd analysis research and applications**
