#!/usr/bin/env python3
"""
🚀 ADVANCE Model Deployment Script
Real-time motion prediction deployment for autonomous vehicles.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import json
import time
from pathlib import Path
from models.advanced_transformer_model import AdvancedTransformerPredictor
from utils import MotionDataset
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ADVANCEDeployment:
    """Deployment class for ADVANCE motion prediction model."""
    
    def __init__(self, model_path='models/advanced_transformer_best.pth', config_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"🖥️ Using device: {self.device}")
        
        # Load configuration
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            # Default configuration
            self.config = {
                'input_dim': 4,
                'hidden_dim': 128,
                'num_heads': 8,
                'num_layers': 4,
                'output_dim': 2,
                'pred_len': 2,
                'num_modes': 5,
                'dropout': 0.1,
                'use_adaptive_attention': True,
                'use_temporal_conv': True
            }
        
        # Load model
        self.model = self._load_model(model_path)
        logger.info(f"✅ Model loaded from {model_path}")
        
        # Performance metrics
        self.inference_times = []
        
    def _load_model(self, model_path):
        """Load the trained model."""
        model = AdvancedTransformerPredictor(
            input_dim=self.config['input_dim'],
            hidden_dim=self.config['hidden_dim'],
            num_heads=self.config['num_heads'],
            num_layers=self.config['num_layers'],
            output_dim=self.config['output_dim'],
            pred_len=self.config['pred_len'],
            num_modes=self.config['num_modes'],
            dropout=self.config['dropout'],
            use_adaptive_attention=self.config['use_adaptive_attention'],
            use_temporal_conv=self.config['use_temporal_conv']
        ).to(self.device)
        
        # Load trained weights
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint)
        model.eval()
        
        return model
    
    def preprocess_input(self, input_data):
        """
        Preprocess input data for prediction.
        
        Args:
            input_data: numpy array of shape [seq_len, 4] or [batch, seq_len, 4]
                       containing [x, y, vx, vy] for each timestep
        
        Returns:
            torch.Tensor: preprocessed input tensor
        """
        if isinstance(input_data, np.ndarray):
            if len(input_data.shape) == 2:
                # Single sequence: [seq_len, 4] -> [1, seq_len, 4]
                input_data = input_data.reshape(1, -1, 4)
            elif len(input_data.shape) == 3:
                # Batch of sequences: [batch, seq_len, 4]
                pass
            else:
                raise ValueError(f"Invalid input shape: {input_data.shape}")
        
        # Convert to tensor and normalize if needed
        input_tensor = torch.tensor(input_data, dtype=torch.float32).to(self.device)
        return input_tensor
    
    def predict(self, input_data, return_uncertainty=False):
        """
        Make predictions using the trained model.
        
        Args:
            input_data: numpy array of shape [seq_len, 4] or [batch, seq_len, 4]
            return_uncertainty: whether to return uncertainty estimates
        
        Returns:
            dict: predictions with trajectories, probabilities, and uncertainty
        """
        start_time = time.time()
        
        # Preprocess input
        input_tensor = self.preprocess_input(input_data)
        
        # Make prediction
        with torch.no_grad():
            if return_uncertainty:
                trajectories, mode_probs, uncertainty = self.model(input_tensor, return_uncertainty=True)
            else:
                trajectories, mode_probs = self.model(input_tensor)
        
        # Convert to numpy
        trajectories = trajectories.cpu().numpy()
        mode_probs = mode_probs.cpu().numpy()
        
        # Calculate inference time
        inference_time = (time.time() - start_time) * 1000  # Convert to ms
        self.inference_times.append(inference_time)
        
        # Prepare results
        results = {
            'trajectories': trajectories,  # [batch, num_modes, pred_len, 2]
            'mode_probabilities': mode_probs,  # [batch, num_modes]
            'inference_time_ms': inference_time,
            'best_mode': np.argmax(mode_probs, axis=-1)
        }
        
        if return_uncertainty:
            results['uncertainty'] = uncertainty.cpu().numpy()
        
        logger.info(f"🔮 Prediction completed in {inference_time:.2f}ms")
        return results
    
    def predict_batch(self, input_batch, return_uncertainty=False):
        """
        Make predictions for a batch of inputs.
        
        Args:
            input_batch: numpy array of shape [batch, seq_len, 4]
            return_uncertainty: whether to return uncertainty estimates
        
        Returns:
            dict: batch predictions
        """
        return self.predict(input_batch, return_uncertainty)
    
    def get_performance_stats(self):
        """Get performance statistics."""
        if not self.inference_times:
            return {}
        
        times = np.array(self.inference_times)
        return {
            'avg_inference_time_ms': np.mean(times),
            'min_inference_time_ms': np.min(times),
            'max_inference_time_ms': np.max(times),
            'std_inference_time_ms': np.std(times),
            'total_predictions': len(times)
        }
    
    def visualize_prediction(self, input_data, predictions, save_path=None):
        """
        Visualize predictions with uncertainty.
        
        Args:
            input_data: input sequence
            predictions: prediction results from self.predict()
            save_path: path to save the plot
        """
        trajectories = predictions['trajectories']
        mode_probs = predictions['mode_probabilities']
        best_mode = predictions['best_mode']
        
        plt.figure(figsize=(12, 8))
        
        # Plot input trajectory
        input_sequence = input_data.reshape(-1, 4)
        plt.plot(input_sequence[:, 0], input_sequence[:, 1], 'bo-', 
                label='Input Trajectory', linewidth=2, markersize=8)
        
        # Plot predicted trajectories for each mode
        colors = ['red', 'green', 'blue', 'orange', 'purple']
        for mode in range(trajectories.shape[1]):
            trajectory = trajectories[0, mode]  # [pred_len, 2]
            prob = mode_probs[0, mode]
            color = colors[mode % len(colors)]
            
            # Plot trajectory
            plt.plot(trajectory[:, 0], trajectory[:, 1], 
                    color=color, linestyle='--', linewidth=2, 
                    label=f'Mode {mode+1} (p={prob:.3f})')
            
            # Mark end point
            plt.plot(trajectory[-1, 0], trajectory[-1, 1], 
                    color=color, marker='o', markersize=10)
        
        # Highlight best mode
        best_trajectory = trajectories[0, best_mode[0]]
        plt.plot(best_trajectory[:, 0], best_trajectory[:, 1], 
                color='black', linewidth=3, label=f'Best Mode (p={mode_probs[0, best_mode[0]]:.3f})')
        plt.plot(best_trajectory[-1, 0], best_trajectory[-1, 1], 
                color='black', marker='o', markersize=12)
        
        plt.title('ADVANCE Motion Prediction with Multi-Modal Outputs', fontsize=14)
        plt.xlabel('X Position', fontsize=12)
        plt.ylabel('Y Position', fontsize=12)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"📊 Plot saved to {save_path}")
        
        plt.show()
    
    def real_time_predict(self, input_queue, output_queue, stop_event):
        """
        Real-time prediction loop for deployment.
        
        Args:
            input_queue: queue for incoming data
            output_queue: queue for predictions
            stop_event: event to stop the loop
        """
        logger.info("🚀 Starting real-time prediction loop...")
        
        while not stop_event.is_set():
            try:
                # Get input data from queue
                if not input_queue.empty():
                    input_data = input_queue.get_nowait()
                    
                    # Make prediction
                    predictions = self.predict(input_data)
                    
                    # Send predictions to output queue
                    output_queue.put(predictions)
                
                time.sleep(0.01)  # Small delay to prevent busy waiting
                
            except Exception as e:
                logger.error(f"❌ Error in real-time prediction: {e}")
                continue
        
        logger.info("🛑 Real-time prediction loop stopped")

def main():
    """Main deployment function."""
    parser = argparse.ArgumentParser(description='ADVANCE Model Deployment')
    parser.add_argument('--model_path', type=str, default='models/advanced_transformer_best.pth',
                       help='Path to trained model')
    parser.add_argument('--config_path', type=str, default=None,
                       help='Path to model configuration')
    parser.add_argument('--test_data', type=str, default='data/better_mock_normalized.csv',
                       help='Path to test data')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize predictions')
    parser.add_argument('--real_time', action='store_true',
                       help='Run in real-time mode')
    
    args = parser.parse_args()
    
    # Initialize deployment
    deployment = ADVANCEDeployment(args.model_path, args.config_path)
    
    # Test prediction
    if args.test_data:
        logger.info(f"🧪 Testing with data from {args.test_data}")
        
        # Load test data
        try:
            dataset = MotionDataset(args.test_data, seq_len=5, pred_len=2)
            if len(dataset) > 0:
                # Get a sample
                sample_input, sample_target = dataset[0]
                sample_input = sample_input.numpy()
                
                # Make prediction
                predictions = deployment.predict(sample_input, return_uncertainty=True)
                
                logger.info("📊 Prediction Results:")
                logger.info(f"  - Input shape: {sample_input.shape}")
                logger.info(f"  - Trajectories shape: {predictions['trajectories'].shape}")
                logger.info(f"  - Mode probabilities: {predictions['mode_probabilities'][0]}")
                logger.info(f"  - Best mode: {predictions['best_mode'][0]}")
                logger.info(f"  - Inference time: {predictions['inference_time_ms']:.2f}ms")
                
                # Visualize if requested
                if args.visualize:
                    deployment.visualize_prediction(sample_input, predictions, 
                                                  save_path='plots/deployment_prediction.png')
                
                # Performance stats
                stats = deployment.get_performance_stats()
                logger.info("📈 Performance Statistics:")
                for key, value in stats.items():
                    logger.info(f"  - {key}: {value:.2f}")
            
        except Exception as e:
            logger.error(f"❌ Error loading test data: {e}")
    
    logger.info("✅ Deployment test completed!")

if __name__ == "__main__":
    main()
