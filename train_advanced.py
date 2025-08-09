import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from utils import MotionDataset
from models.advanced_transformer_model import (
    AdvancedTransformerPredictor, CVAETransformerPredictor, 
    EnsembleTransformerPredictor, LightweightTransformerPredictor
)
from models.enhanced_transformer_model import EnhancedTransformerPredictor
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import time
import json
from tqdm import tqdm
import seaborn as sns

class AdvancedMotionPredictionTrainer:
    """Advanced trainer for motion prediction models with research-focused features."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results = {}
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        print(f"🚀 Using device: {self.device}")
        print(f"📊 Configuration: {json.dumps(config, indent=2)}")
        
    def load_data(self):
        """Load and split data into train/val/test sets."""
        print("📂 Loading dataset...")
        
        # Load dataset
        dataset = MotionDataset(
            self.config['data_path'],
            seq_len=self.config['seq_len'],
            pred_len=self.config['pred_len']
        )
        
        # Split dataset
        total_size = len(dataset)
        train_size = int(0.7 * total_size)
        val_size = int(0.15 * total_size)
        test_size = total_size - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        # Create dataloaders
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.config['batch_size'], shuffle=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.config['batch_size'], shuffle=False
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.config['batch_size'], shuffle=False
        )
        
        print(f"✅ Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
        
    def create_model(self):
        """Create the specified model."""
        print(f"🤖 Creating {self.config['model_type']} model...")
        
        if self.config['model_type'] == 'advanced_transformer':
            self.model = AdvancedTransformerPredictor(
                input_dim=self.config['input_dim'],
                hidden_dim=self.config['hidden_dim'],
                num_heads=self.config['num_heads'],
                num_layers=self.config['num_layers'],
                output_dim=self.config['output_dim'],
                pred_len=self.config['pred_len'],
                num_modes=self.config.get('num_modes', 5),
                dropout=self.config['dropout'],
                use_adaptive_attention=self.config.get('use_adaptive_attention', True),
                use_temporal_conv=self.config.get('use_temporal_conv', True)
            ).to(self.device)
            
        elif self.config['model_type'] == 'cvae_transformer':
            self.model = CVAETransformerPredictor(
                input_dim=self.config['input_dim'],
                hidden_dim=self.config['hidden_dim'],
                latent_dim=self.config.get('latent_dim', 32),
                num_modes=self.config.get('num_modes', 5),
                num_heads=self.config['num_heads'],
                num_layers=self.config['num_layers'],
                output_dim=self.config['output_dim'],
                pred_len=self.config['pred_len'],
                dropout=self.config['dropout']
            ).to(self.device)
            
        elif self.config['model_type'] == 'ensemble_transformer':
            self.model = EnsembleTransformerPredictor(
                num_models=self.config.get('num_models', 5),
                input_dim=self.config['input_dim'],
                hidden_dim=self.config['hidden_dim'],
                num_heads=self.config['num_heads'],
                num_layers=self.config['num_layers'],
                output_dim=self.config['output_dim'],
                pred_len=self.config['pred_len'],
                dropout=self.config['dropout']
            ).to(self.device)
            
        elif self.config['model_type'] == 'lightweight_transformer':
            self.model = LightweightTransformerPredictor(
                input_dim=self.config['input_dim'],
                hidden_dim=self.config['hidden_dim'],
                num_heads=self.config['num_heads'],
                num_layers=self.config['num_layers'],
                output_dim=self.config['output_dim'],
                pred_len=self.config['pred_len'],
                dropout=self.config['dropout']
            ).to(self.device)
            
        else:
            raise ValueError(f"Unknown model type: {self.config['model_type']}")
        
        print(f"✅ Model created: {self.model.__class__.__name__}")
        print(f"📊 Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def create_optimizer(self):
        """Create optimizer and scheduler."""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.config['num_epochs']
        )
        
        print(f"✅ Optimizer created: AdamW with CosineAnnealingLR")
        
    def compute_loss(self, predictions, targets, mode_probs=None, mu=None, logvar=None):
        """Compute loss based on model type."""
        if self.config['model_type'] == 'cvae_transformer':
            # CVAE loss: reconstruction + KL divergence
            trajectories, mode_probs, mu, logvar = predictions
            
            # Reconstruction loss (MSE for each mode)
            recon_loss = 0
            for i in range(trajectories.shape[1]):
                mode_pred = trajectories[:, i, :, :]  # [batch, pred_len, 2]
                recon_loss += F.mse_loss(mode_pred, targets)
            recon_loss /= trajectories.shape[1]
            
            # KL divergence loss
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            kl_loss = kl_loss.mean()
            
            # Total loss
            total_loss = recon_loss + self.config.get('kl_weight', 0.1) * kl_loss
            
            return total_loss, {'recon_loss': recon_loss.item(), 'kl_loss': kl_loss.item()}
            
        elif self.config['model_type'] == 'ensemble_transformer':
            # Ensemble loss: mean prediction MSE
            mean_pred, var_pred, epistemic_uncertainty = predictions
            mse_loss = F.mse_loss(mean_pred, targets)
            
            # Uncertainty regularization
            uncertainty_loss = torch.mean(var_pred)
            
            total_loss = mse_loss + self.config.get('uncertainty_weight', 0.01) * uncertainty_loss
            
            return total_loss, {'mse_loss': mse_loss.item(), 'uncertainty_loss': uncertainty_loss.item()}
            
        else:
            # Standard multi-modal loss
            if isinstance(predictions, tuple):
                trajectories, mode_probs = predictions
                
                # Compute loss for each mode
                mode_losses = []
                for i in range(trajectories.shape[1]):
                    mode_pred = trajectories[:, i, :, :]  # [batch, pred_len, 2]
                    mode_loss = F.mse_loss(mode_pred, targets, reduction='none')  # [batch, pred_len, 2]
                    mode_loss = mode_loss.mean(dim=(1, 2))  # [batch]
                    mode_losses.append(mode_loss)
                
                # Stack mode losses and compute weighted loss
                mode_losses = torch.stack(mode_losses, dim=1)  # [batch, num_modes]
                weighted_loss = torch.sum(mode_probs * mode_losses, dim=1).mean()
                
                return weighted_loss, {'weighted_loss': weighted_loss.item()}
            else:
                # Single prediction
                return F.mse_loss(predictions, targets), {'mse_loss': F.mse_loss(predictions, targets).item()}
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        epoch_loss = 0.0
        epoch_metrics = {}
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, (X_batch, y_batch) in enumerate(progress_bar):
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(X_batch)
            
            # Compute loss
            loss, metrics = self.compute_loss(predictions, y_batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            epoch_loss += loss.item()
            
            # Update metrics
            for key, value in metrics.items():
                if key not in epoch_metrics:
                    epoch_metrics[key] = 0.0
                epoch_metrics[key] += value
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{loss.item():.4f}",
                'Avg Loss': f"{epoch_loss/(batch_idx+1):.4f}"
            })
        
        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= len(self.train_loader)
        
        return epoch_loss / len(self.train_loader), epoch_metrics
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        val_loss = 0.0
        val_metrics = {}
        predictions_list = []
        targets_list = []
        
        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                predictions = self.model(X_batch)
                loss, metrics = self.compute_loss(predictions, y_batch)
                
                val_loss += loss.item()
                
                # Store predictions and targets for analysis
                if isinstance(predictions, tuple):
                    trajectories, mode_probs = predictions
                    # Use the most likely mode
                    most_likely_mode = torch.argmax(mode_probs, dim=1)
                    batch_predictions = trajectories[torch.arange(trajectories.shape[0]), most_likely_mode]
                else:
                    batch_predictions = predictions
                
                predictions_list.append(batch_predictions.cpu())
                targets_list.append(y_batch.cpu())
                
                # Update metrics
                for key, value in metrics.items():
                    if key not in val_metrics:
                        val_metrics[key] = 0.0
                    val_metrics[key] += value
        
        # Average metrics
        val_loss /= len(self.val_loader)
        for key in val_metrics:
            val_metrics[key] /= len(self.val_loader)
        
        # Compute additional metrics
        all_predictions = torch.cat(predictions_list, dim=0)
        all_targets = torch.cat(targets_list, dim=0)
        
        mse = F.mse_loss(all_predictions, all_targets).item()
        mae = F.l1_loss(all_predictions, all_targets).item()
        rmse = torch.sqrt(F.mse_loss(all_predictions, all_targets)).item()
        
        val_metrics.update({
            'mse': mse,
            'mae': mae,
            'rmse': rmse
        })
        
        return val_loss, val_metrics
    
    def train(self):
        """Main training loop."""
        print("🎯 Starting training...")
        
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config['num_epochs']):
            print(f"\n📅 Epoch {epoch+1}/{self.config['num_epochs']}")
            
            # Train
            train_loss, train_metrics = self.train_epoch()
            train_losses.append(train_loss)
            
            # Validate
            val_loss, val_metrics = self.validate()
            val_losses.append(val_loss)
            
            # Update scheduler
            self.scheduler.step()
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            print(f"Train Metrics: {train_metrics}")
            print(f"Val Metrics: {val_metrics}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                # Save model
                model_path = f"models/{self.config['model_type']}_best.pth"
                torch.save(self.model.state_dict(), model_path)
                print(f"💾 Best model saved: {model_path}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= self.config.get('patience', 10):
                print(f"🛑 Early stopping after {epoch+1} epochs")
                break
        
        # Save training curves
        self.plot_training_curves(train_losses, val_losses)
        
        # Store results
        self.results['training'] = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss,
            'final_epoch': epoch + 1
        }
        
        print("✅ Training completed!")
        
    def plot_training_curves(self, train_losses, val_losses):
        """Plot training curves."""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss', color='blue')
        plt.plot(val_losses, label='Val Loss', color='red')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        plt.plot(val_losses, label='Val Loss', color='red')
        plt.title('Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f"plots/{self.config['model_type']}_training_curves.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def evaluate(self):
        """Evaluate the model on test set."""
        print("🔍 Evaluating model...")
        
        # Load best model
        model_path = f"models/{self.config['model_type']}_best.pth"
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"📂 Loaded best model from {model_path}")
        else:
            print("⚠️ No best model found, using current model")
        
        self.model.eval()
        test_loss = 0.0
        test_metrics = {}
        predictions_list = []
        targets_list = []
        uncertainties_list = []
        
        inference_times = []
        
        with torch.no_grad():
            for X_batch, y_batch in self.test_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                # Measure inference time
                start_time = time.time()
                predictions = self.model(X_batch)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
                
                loss, metrics = self.compute_loss(predictions, y_batch)
                test_loss += loss.item()
                
                # Store predictions and targets
                if isinstance(predictions, tuple):
                    if len(predictions) == 2:
                        trajectories, mode_probs = predictions
                        # Use the most likely mode
                        most_likely_mode = torch.argmax(mode_probs, dim=1)
                        batch_predictions = trajectories[torch.arange(trajectories.shape[0]), most_likely_mode]
                    else:
                        trajectories, mode_probs, uncertainty = predictions
                        most_likely_mode = torch.argmax(mode_probs, dim=1)
                        batch_predictions = trajectories[torch.arange(trajectories.shape[0]), most_likely_mode]
                        uncertainties_list.append(uncertainty.cpu())
                else:
                    batch_predictions = predictions
                
                predictions_list.append(batch_predictions.cpu())
                targets_list.append(y_batch.cpu())
                
                # Update metrics
                for key, value in metrics.items():
                    if key not in test_metrics:
                        test_metrics[key] = 0.0
                    test_metrics[key] += value
        
        # Average metrics
        test_loss /= len(self.test_loader)
        for key in test_metrics:
            test_metrics[key] /= len(self.test_loader)
        
        # Compute additional metrics
        all_predictions = torch.cat(predictions_list, dim=0)
        all_targets = torch.cat(targets_list, dim=0)
        
        mse = F.mse_loss(all_predictions, all_targets).item()
        mae = F.l1_loss(all_predictions, all_targets).item()
        rmse = torch.sqrt(F.mse_loss(all_predictions, all_targets)).item()
        
        # Compute 95th percentile error
        errors = torch.norm(all_predictions - all_targets, dim=-1)
        percentile_95 = torch.quantile(errors, 0.95).item()
        
        test_metrics.update({
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'percentile_95': percentile_95,
            'avg_inference_time': np.mean(inference_times) * 1000  # Convert to ms
        })
        
        # Store results
        self.results['evaluation'] = test_metrics
        
        # Save results
        results_path = f"results/{self.config['model_type']}_results.json"
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"📊 Test Results:")
        for key, value in test_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # Plot sample predictions
        self.plot_sample_predictions(all_predictions[:10], all_targets[:10])
        
        return test_metrics
    
    def plot_sample_predictions(self, predictions, targets):
        """Plot sample predictions vs targets."""
        plt.figure(figsize=(15, 5))
        
        for i in range(min(3, len(predictions))):
            plt.subplot(1, 3, i+1)
            
            # Plot target trajectory
            target_traj = targets[i].numpy()
            plt.plot(target_traj[:, 0], target_traj[:, 1], 'bo-', label='Target', linewidth=2, markersize=8)
            
            # Plot predicted trajectory
            pred_traj = predictions[i].numpy()
            plt.plot(pred_traj[:, 0], pred_traj[:, 1], 'ro--', label='Predicted', linewidth=2, markersize=8)
            
            plt.title(f'Sample {i+1}: Trajectory Prediction')
            plt.xlabel('X')
            plt.ylabel('Y')
            plt.legend()
            plt.grid(True)
            plt.axis('equal')
        
        plt.tight_layout()
        plt.savefig(f"plots/{self.config['model_type']}_sample_predictions.png", dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Main function to run the advanced training."""
    
    # Configuration for different model types
    configs = {
        'advanced_transformer': {
            'model_type': 'advanced_transformer',
            'data_path': 'data/better_mock_normalized.csv',
            'seq_len': 5,  # Changed from 10 to 5 to match data
            'pred_len': 2,  # Changed from 5 to 2 to match data
            'input_dim': 4,
            'output_dim': 2,
            'hidden_dim': 128,
            'num_heads': 8,
            'num_layers': 4,
            'num_modes': 5,
            'batch_size': 32,
            'num_epochs': 50,
            'learning_rate': 0.001,
            'weight_decay': 0.01,
            'dropout': 0.1,
            'use_adaptive_attention': True,
            'use_temporal_conv': True,
            'patience': 10
        },
        'cvae_transformer': {
            'model_type': 'cvae_transformer',
            'data_path': 'data/better_mock_normalized.csv',
            'seq_len': 5,  # Changed from 10 to 5
            'pred_len': 2,  # Changed from 5 to 2
            'input_dim': 4,
            'output_dim': 2,
            'hidden_dim': 128,
            'num_heads': 8,
            'num_layers': 4,
            'latent_dim': 32,
            'num_modes': 5,
            'batch_size': 32,
            'num_epochs': 50,
            'learning_rate': 0.001,
            'weight_decay': 0.01,
            'dropout': 0.1,
            'kl_weight': 0.1,
            'patience': 10
        },
        'ensemble_transformer': {
            'model_type': 'ensemble_transformer',
            'data_path': 'data/better_mock_normalized.csv',
            'seq_len': 5,  # Changed from 10 to 5
            'pred_len': 2,  # Changed from 5 to 2
            'input_dim': 4,
            'output_dim': 2,
            'hidden_dim': 128,
            'num_heads': 8,
            'num_layers': 4,
            'num_models': 5,
            'batch_size': 32,
            'num_epochs': 50,
            'learning_rate': 0.001,
            'weight_decay': 0.01,
            'dropout': 0.1,
            'uncertainty_weight': 0.01,
            'patience': 10
        },
        'lightweight_transformer': {
            'model_type': 'lightweight_transformer',
            'data_path': 'data/better_mock_normalized.csv',
            'seq_len': 5,  # Changed from 10 to 5
            'pred_len': 2,  # Changed from 5 to 2
            'input_dim': 4,
            'output_dim': 2,
            'hidden_dim': 64,
            'num_heads': 4,
            'num_layers': 2,
            'batch_size': 32,
            'num_epochs': 50,
            'learning_rate': 0.001,
            'weight_decay': 0.01,
            'dropout': 0.1,
            'patience': 10
        }
    }
    
    # Select model type (change this to test different models)
    model_type = 'advanced_transformer'  # Options: 'advanced_transformer', 'cvae_transformer', 'ensemble_transformer', 'lightweight_transformer'
    
    if model_type not in configs:
        print(f"❌ Unknown model type: {model_type}")
        print(f"Available options: {list(configs.keys())}")
        return
    
    config = configs[model_type]
    
    # Create trainer and run training
    trainer = AdvancedMotionPredictionTrainer(config)
    trainer.load_data()
    trainer.create_model()
    trainer.create_optimizer()
    trainer.train()
    trainer.evaluate()
    
    print(f"\n🎯 Training and evaluation completed for {model_type}!")
    print(f"📊 Results saved to: results/{model_type}_results.json")
    print(f"📈 Plots saved to: plots/{model_type}_*.png")

if __name__ == "__main__":
    main()
