import torch
from torch.utils.data import DataLoader, random_split
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from app.training import ShanghaiTechDataset, CrowdTrainer
from app.models.cnn_stub import CNNModel
from app.models.self_onn_stub import SelfONNModel

# Configuration
DATASET_PATH = "../ShanghaiTech"  # Relative to backend folder
BATCH_SIZE = 4
EPOCHS = 50  # Start with fewer epochs for testing
LEARNING_RATE = 1e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {DEVICE}")

def train_csrnet():
    """Train CSRNet model."""
    print("\n" + "="*60)
    print("Training CSRNet on ShanghaiTech Part A")
    print("="*60)
    
    print("Loading ShanghaiTech dataset (Part A)...")
    dataset = ShanghaiTechDataset(
        root_dir=DATASET_PATH,
        part='A',
        split='train',
        image_size=(512, 512),
        sigma=15.0
    )
    
    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create model
    print("Creating CSRNet model...")
    model = CNNModel(architecture='csrnet', pretrained=True)
    
    # Train
    trainer = CrowdTrainer(model, device=DEVICE, learning_rate=LEARNING_RATE)
    
    print("Starting training...")
    history = trainer.train(train_loader, val_loader, epochs=EPOCHS, 
                           save_dir='./checkpoints/csrnet')
    
    trainer.plot_training_history(save_path='./csrnet_history.png')
    print("✓ CSRNet training complete!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")

def train_self_onn():
    """Train Self-ONN hybrid model."""
    print("\n" + "="*60)
    print("Training Self-ONN Hybrid on ShanghaiTech Part B")
    print("="*60)
    
    print("Loading ShanghaiTech dataset (Part B)...")
    dataset = ShanghaiTechDataset(
        root_dir=DATASET_PATH,
        part='B',
        split='train',
        image_size=(512, 512),
        sigma=15.0
    )
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create model
    print("Creating Self-ONN hybrid model...")
    model = SelfONNModel(backbone_type='hybrid', pretrained=True)
    
    # Train
    trainer = CrowdTrainer(model, device=DEVICE, learning_rate=LEARNING_RATE)
    
    print("Starting training...")
    history = trainer.train(train_loader, val_loader, epochs=EPOCHS,
                           save_dir='./checkpoints/self_onn_hybrid')
    
    trainer.plot_training_history(save_path='./self_onn_history.png')
    print("✓ Self-ONN training complete!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")

if __name__ == '__main__':
    try:
        # Train both models
        train_csrnet()
        train_self_onn()
        print("\n" + "="*60)
        print("All training complete!")
        print("="*60)
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()