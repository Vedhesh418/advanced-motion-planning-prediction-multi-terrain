import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from models.enhanced_transformer_model import EnhancedTransformerPredictor, MultiModalTransformerPredictor
from utils import MotionDataset
from torch.utils.data import DataLoader
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

class MotionVisualizer:
    def __init__(self, model_path, model_type='enhanced_transformer'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        
        # Load model
        self.load_model(model_path)
        
        # Create output directory
        os.makedirs('plots', exist_ok=True)
        
    def load_model(self, model_path):
        """Load the trained model"""
        if self.model_type == 'enhanced_transformer':
            self.model = EnhancedTransformerPredictor(
                input_dim=4, hidden_dim=128, num_heads=8, num_layers=4,
                output_dim=2, pred_len=5, dropout=0.1
            ).to(self.device)
        elif self.model_type == 'multimodal':
            self.model = MultiModalTransformerPredictor(
                input_dim=4, hidden_dim=128, num_heads=8, num_layers=4,
                output_dim=2, pred_len=5, num_modes=5, dropout=0.1
            ).to(self.device)
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        print(f"🤖 Loaded {self.model_type} model from {model_path}")
        
    def predict_trajectory(self, input_sequence):
        """Predict trajectory for given input sequence"""
        with torch.no_grad():
            input_tensor = torch.tensor(input_sequence, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            if self.model_type == 'multimodal':
                predictions, mode_probs = self.model(input_tensor)
                # Return all modes and their probabilities
                return predictions.cpu().numpy()[0], mode_probs.cpu().numpy()[0]
            else:
                predictions = self.model(input_tensor)
                return predictions.cpu().numpy()[0], None
                
    def visualize_single_prediction(self, input_sequence, target_sequence=None, save_path=None):
        """Visualize a single trajectory prediction"""
        predictions, mode_probs = self.predict_trajectory(input_sequence)
        
        plt.figure(figsize=(12, 8))
        
        # Plot input sequence
        input_x = input_sequence[:, 0]
        input_y = input_sequence[:, 1]
        plt.plot(input_x, input_y, 'bo-', label='Input Trajectory', linewidth=2, markersize=8)
        
        # Plot predictions
        if self.model_type == 'multimodal':
            # Plot all modes with different colors
            colors = plt.cm.Set3(np.linspace(0, 1, len(predictions)))
            for i, (trajectory, prob) in enumerate(zip(predictions, mode_probs)):
                plt.plot(trajectory[:, 0], trajectory[:, 1], '--', 
                        color=colors[i], alpha=0.7, linewidth=2,
                        label=f'Mode {i+1} (p={prob:.2f})')
            
            # Highlight the most likely mode
            best_mode = np.argmax(mode_probs)
            plt.plot(predictions[best_mode][:, 0], predictions[best_mode][:, 1], 'r-', 
                    linewidth=3, label=f'Best Mode (p={mode_probs[best_mode]:.2f})')
        else:
            plt.plot(predictions[:, 0], predictions[:, 1], 'ro--', 
                    label='Predicted Trajectory', linewidth=2, markersize=8)
        
        # Plot target if provided
        if target_sequence is not None:
            plt.plot(target_sequence[:, 0], target_sequence[:, 1], 'go-', 
                    label='Target Trajectory', linewidth=2, markersize=8)
        
        plt.title('Trajectory Prediction Visualization')
        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def visualize_multiple_predictions(self, dataset_path, num_samples=5, save_path=None):
        """Visualize multiple predictions from the dataset"""
        # Load dataset
        dataset = MotionDataset(dataset_path, seq_len=10, pred_len=5)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, (input_seq, target_seq) in enumerate(dataloader):
            if i >= num_samples:
                break
                
            input_seq = input_seq.squeeze(0).numpy()
            target_seq = target_seq.squeeze(0).numpy()
            
            predictions, mode_probs = self.predict_trajectory(input_seq)
            
            ax = axes[i]
            
            # Plot input sequence
            ax.plot(input_seq[:, 0], input_seq[:, 1], 'bo-', label='Input', linewidth=2)
            
            # Plot predictions
            if self.model_type == 'multimodal':
                best_mode = np.argmax(mode_probs)
                ax.plot(predictions[best_mode][:, 0], predictions[best_mode][:, 1], 'ro--', 
                       label='Predicted', linewidth=2)
            else:
                ax.plot(predictions[:, 0], predictions[:, 1], 'ro--', 
                       label='Predicted', linewidth=2)
            
            # Plot target
            ax.plot(target_seq[:, 0], target_seq[:, 1], 'go-', label='Target', linewidth=2)
            
            ax.set_title(f'Sample {i+1}')
            ax.set_xlabel('X Position')
            ax.set_ylabel('Y Position')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.axis('equal')
        
        # Hide unused subplots
        for i in range(num_samples, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def analyze_prediction_errors(self, dataset_path, save_path=None):
        """Analyze prediction errors across the dataset"""
        dataset = MotionDataset(dataset_path, seq_len=10, pred_len=5)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        all_errors = []
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for input_seq, target_seq in dataloader:
                input_seq, target_seq = input_seq.to(self.device), target_seq.to(self.device)
                
                if self.model_type == 'multimodal':
                    predictions, mode_probs = self.model(input_seq)
                    # Use the most likely mode
                    mode_idx = torch.argmax(mode_probs, dim=1)
                    predictions = predictions[torch.arange(len(predictions)), mode_idx]
                else:
                    predictions = self.model(input_seq)
                
                # Calculate errors
                errors = torch.norm(predictions - target_seq, dim=-1)  # Euclidean distance
                all_errors.extend(errors.cpu().numpy().flatten())
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target_seq.cpu().numpy())
        
        all_errors = np.array(all_errors)
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        # Plot error distribution
        plt.figure(figsize=(15, 5))
        
        # Error histogram
        plt.subplot(1, 3, 1)
        plt.hist(all_errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Prediction Error Distribution')
        plt.xlabel('Euclidean Distance Error')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Error vs prediction horizon
        plt.subplot(1, 3, 2)
        mean_errors_by_horizon = np.mean(all_errors.reshape(-1, 5), axis=0)
        plt.plot(range(1, 6), mean_errors_by_horizon, 'ro-', linewidth=2)
        plt.title('Mean Error vs Prediction Horizon')
        plt.xlabel('Prediction Step')
        plt.ylabel('Mean Error')
        plt.grid(True, alpha=0.3)
        
        # Scatter plot of predictions vs targets
        plt.subplot(1, 3, 3)
        predictions_flat = all_predictions.reshape(-1, 2)
        targets_flat = all_targets.reshape(-1, 2)
        plt.scatter(targets_flat[:, 0], predictions_flat[:, 0], alpha=0.5, label='X coordinate')
        plt.scatter(targets_flat[:, 1], predictions_flat[:, 1], alpha=0.5, label='Y coordinate')
        plt.plot([0, 1], [0, 1], 'r--', linewidth=2)  # Perfect prediction line
        plt.title('Predictions vs Targets')
        plt.xlabel('Target')
        plt.ylabel('Prediction')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print statistics
        print(f"📊 Error Analysis:")
        print(f"  Mean Error: {np.mean(all_errors):.4f}")
        print(f"  Std Error: {np.std(all_errors):.4f}")
        print(f"  Median Error: {np.median(all_errors):.4f}")
        print(f"  95th Percentile Error: {np.percentile(all_errors, 95):.4f}")
        
    def create_trajectory_heatmap(self, dataset_path, save_path=None):
        """Create a heatmap showing trajectory density"""
        dataset = MotionDataset(dataset_path, seq_len=10, pred_len=5)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
        
        all_positions = []
        
        with torch.no_grad():
            for input_seq, target_seq in dataloader:
                input_seq, target_seq = input_seq.to(self.device), target_seq.to(self.device)
                
                if self.model_type == 'multimodal':
                    predictions, mode_probs = self.model(input_seq)
                    mode_idx = torch.argmax(mode_probs, dim=1)
                    predictions = predictions[torch.arange(len(predictions)), mode_idx]
                else:
                    predictions = self.model(input_seq)
                
                # Collect all positions
                all_positions.extend(predictions.cpu().numpy().reshape(-1, 2))
                all_positions.extend(target_seq.cpu().numpy().reshape(-1, 2))
        
        all_positions = np.array(all_positions)
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        
        # Create 2D histogram
        heatmap, xedges, yedges = np.histogram2d(
            all_positions[:, 0], all_positions[:, 1], 
            bins=50, range=[[0, 1], [0, 1]]
        )
        
        # Plot heatmap
        plt.imshow(heatmap.T, origin='lower', extent=[0, 1, 0, 1], 
                  cmap='viridis', aspect='equal')
        plt.colorbar(label='Position Density')
        plt.title('Trajectory Position Heatmap')
        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def main():
    # Example usage
    model_path = 'models/enhanced_transformer_best.pth'  # Update with your model path
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first using train_enhanced.py")
        return
    
    visualizer = MotionVisualizer(model_path, model_type='enhanced_transformer')
    
    # Example input sequence
    example_input = np.array([
        [0.1, 0.1, 0.05, 0.05],
        [0.15, 0.15, 0.05, 0.05],
        [0.2, 0.2, 0.05, 0.05],
        [0.25, 0.25, 0.05, 0.05],
        [0.3, 0.3, 0.05, 0.05],
        [0.35, 0.35, 0.05, 0.05],
        [0.4, 0.4, 0.05, 0.05],
        [0.45, 0.45, 0.05, 0.05],
        [0.5, 0.5, 0.05, 0.05],
        [0.55, 0.55, 0.05, 0.05]
    ])
    
    # Visualize single prediction
    visualizer.visualize_single_prediction(example_input, save_path='plots/single_prediction.png')
    
    # Visualize multiple predictions
    visualizer.visualize_multiple_predictions('data/better_mock_normalized.csv', 
                                           save_path='plots/multiple_predictions.png')
    
    # Analyze errors
    visualizer.analyze_prediction_errors('data/better_mock_normalized.csv', 
                                       save_path='plots/error_analysis.png')
    
    # Create trajectory heatmap
    visualizer.create_trajectory_heatmap('data/better_mock_normalized.csv', 
                                       save_path='plots/trajectory_heatmap.png')

if __name__ == "__main__":
    main()
