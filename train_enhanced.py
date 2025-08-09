import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from utils import MotionDataset
from models.enhanced_transformer_model import EnhancedTransformerPredictor, MultiModalTransformerPredictor
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

class MotionPredictionTrainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")
        
        # Create output directory
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        
    def load_data(self):
        """Load and split data into train/validation/test sets"""
        print("📊 Loading dataset...")
        
        # Load full dataset
        full_dataset = MotionDataset(
            self.config['data_path'], 
            seq_len=self.config['seq_len'], 
            pred_len=self.config['pred_len']
        )
        
        # Split dataset
        total_size = len(full_dataset)
        train_size = int(0.7 * total_size)
        val_size = int(0.15 * total_size)
        test_size = total_size - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=True,
            num_workers=0
        )
        self.val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False,
            num_workers=0
        )
        self.test_loader = DataLoader(
            test_dataset, 
            batch_size=self.config['batch_size'], 
            shuffle=False,
            num_workers=0
        )
        
        print(f"📈 Dataset split: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
        
    def create_model(self):
        """Create and initialize the model"""
        if self.config['model_type'] == 'enhanced_transformer':
            self.model = EnhancedTransformerPredictor(
                input_dim=self.config['input_dim'],
                hidden_dim=self.config['hidden_dim'],
                num_heads=self.config['num_heads'],
                num_layers=self.config['num_layers'],
                output_dim=self.config['output_dim'],
                pred_len=self.config['pred_len'],
                dropout=self.config['dropout']
            ).to(self.device)
        elif self.config['model_type'] == 'multimodal':
            self.model = MultiModalTransformerPredictor(
                input_dim=self.config['input_dim'],
                hidden_dim=self.config['hidden_dim'],
                num_heads=self.config['num_heads'],
                num_layers=self.config['num_layers'],
                output_dim=self.config['output_dim'],
                pred_len=self.config['pred_len'],
                num_modes=self.config['num_modes'],
                dropout=self.config['dropout']
            ).to(self.device)
        else:
            raise ValueError(f"Unknown model type: {self.config['model_type']}")
            
        print(f"🤖 Created {self.config['model_type']} model")
        
    def create_optimizer(self):
        """Create optimizer and scheduler"""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config['num_epochs']
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (X_batch, y_batch) in enumerate(self.train_loader):
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.config['model_type'] == 'multimodal':
                predictions, mode_probs = self.model(X_batch)
                # Use the most likely mode for training
                mode_idx = torch.argmax(mode_probs, dim=1)
                predictions = predictions[torch.arange(len(predictions)), mode_idx]
            else:
                predictions = self.model(X_batch)
            
            loss = self.criterion(predictions, y_batch)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
                
        return total_loss / num_batches
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                if self.config['model_type'] == 'multimodal':
                    predictions, mode_probs = self.model(X_batch)
                    mode_idx = torch.argmax(mode_probs, dim=1)
                    predictions = predictions[torch.arange(len(predictions)), mode_idx]
                else:
                    predictions = self.model(X_batch)
                
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item()
                num_batches += 1
                
        return total_loss / num_batches
    
    def train(self):
        """Main training loop"""
        print("🎯 Starting training...")
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        for epoch in range(self.config['num_epochs']):
            print(f"\n📅 Epoch {epoch+1}/{self.config['num_epochs']}")
            
            # Train
            train_loss = self.train_epoch()
            train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate()
            val_losses.append(val_loss)
            
            print(f"✅ Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), f"models/{self.config['model_type']}_best.pth")
                print(f"💾 Saved best model (Val Loss: {val_loss:.4f})")
            
            # Update learning rate
            self.scheduler.step()
            
        # Plot training curves
        self.plot_training_curves(train_losses, val_losses)
        
        print(f"\n🎉 Training completed! Best validation loss: {best_val_loss:.4f}")
        
    def plot_training_curves(self, train_losses, val_losses):
        """Plot training and validation loss curves"""
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss', color='blue')
        plt.plot(val_losses, label='Validation Loss', color='red')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig('plots/training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def evaluate(self):
        """Evaluate the model on test set"""
        print("\n🔍 Evaluating model on test set...")
        
        # Load best model
        self.model.load_state_dict(torch.load(f"models/{self.config['model_type']}_best.pth"))
        self.model.eval()
        
        test_loss = 0.0
        predictions_list = []
        targets_list = []
        
        with torch.no_grad():
            for X_batch, y_batch in self.test_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                if self.config['model_type'] == 'multimodal':
                    predictions, mode_probs = self.model(X_batch)
                    mode_idx = torch.argmax(mode_probs, dim=1)
                    predictions = predictions[torch.arange(len(predictions)), mode_idx]
                else:
                    predictions = self.model(X_batch)
                
                loss = self.criterion(predictions, y_batch)
                test_loss += loss.item()
                
                predictions_list.append(predictions.cpu().numpy())
                targets_list.append(y_batch.cpu().numpy())
        
        # Calculate metrics
        predictions_array = np.concatenate(predictions_list, axis=0)
        targets_array = np.concatenate(targets_list, axis=0)
        
        mse = mean_squared_error(targets_array.reshape(-1, 2), predictions_array.reshape(-1, 2))
        mae = mean_absolute_error(targets_array.reshape(-1, 2), predictions_array.reshape(-1, 2))
        
        print(f"📊 Test Results:")
        print(f"  MSE: {mse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {np.sqrt(mse):.4f}")
        
        # Plot sample predictions
        self.plot_sample_predictions(predictions_array, targets_array)
        
    def plot_sample_predictions(self, predictions, targets):
        """Plot sample predictions vs targets"""
        plt.figure(figsize=(15, 5))
        
        # Plot first few samples
        num_samples = min(3, len(predictions))
        
        for i in range(num_samples):
            plt.subplot(1, num_samples, i+1)
            
            # Plot target trajectory
            target_traj = targets[i]
            plt.plot(target_traj[:, 0], target_traj[:, 1], 'bo-', label='Target', linewidth=2)
            
            # Plot predicted trajectory
            pred_traj = predictions[i]
            plt.plot(pred_traj[:, 0], pred_traj[:, 1], 'ro--', label='Predicted', linewidth=2)
            
            plt.title(f'Sample {i+1}')
            plt.xlabel('X')
            plt.ylabel('Y')
            plt.legend()
            plt.grid(True)
            plt.axis('equal')
        
        plt.tight_layout()
        plt.savefig('plots/sample_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    # Configuration
    config = {
        'data_path': 'data/better_mock_normalized.csv',
        'model_type': 'enhanced_transformer',  # or 'multimodal'
        'seq_len': 10,
        'pred_len': 5,
        'input_dim': 4,
        'output_dim': 2,
        'hidden_dim': 128,
        'num_heads': 8,
        'num_layers': 4,
        'num_modes': 5,  # for multimodal model
        'batch_size': 32,
        'num_epochs': 50,
        'learning_rate': 0.001,
        'weight_decay': 0.01,
        'dropout': 0.1
    }
    
    # Initialize trainer
    trainer = MotionPredictionTrainer(config)
    
    # Load data
    trainer.load_data()
    
    # Create model
    trainer.create_model()
    
    # Create optimizer
    trainer.create_optimizer()
    
    # Train
    trainer.train()
    
    # Evaluate
    trainer.evaluate()
    
    print("\n🎯 Training and evaluation completed!")
