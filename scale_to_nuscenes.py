#!/usr/bin/env python3
"""
🚀 ADVANCE Model Scaling to nuScenes Dataset
Scales the trained ADVANCE model from mock data to real-world nuScenes dataset.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import logging
import subprocess
from datetime import datetime
import torch

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from deploy_model import ADVANCEDeployment
from train_advanced import AdvancedMotionPredictionTrainer

class ADVANCEScaler:
    """Scaler for ADVANCE model from mock data to nuScenes."""
    
    def __init__(self, base_model_path='models/advanced_transformer_best.pth'):
        """
        Initialize ADVANCE scaler.
        
        Args:
            base_model_path: Path to base trained model
        """
        self.base_model_path = Path(base_model_path)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create directories
        self.dirs = {
            'data': Path('data'),
            'models': Path('models'),
            'results': Path('results'),
            'plots': Path('plots'),
            'logs': Path('logs')
        }
        
        for dir_path in self.dirs.values():
            dir_path.mkdir(exist_ok=True)
        
        logger.info(f"🚀 Initialized ADVANCE scaler with timestamp: {self.timestamp}")
    
    def check_nuscenes_availability(self):
        """Check if nuScenes devkit is available."""
        try:
            import nuscenes
            logger.info("✅ nuScenes devkit is available")
            return True
        except ImportError:
            logger.warning("⚠️ nuScenes devkit not installed")
            logger.info("💡 Install with: pip install nuscenes-devkit")
            return False
    
    def install_nuscenes(self):
        """Install nuScenes devkit."""
        logger.info("🔧 Installing nuScenes devkit...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "nuscenes-devkit"], 
                         check=True, capture_output=True, text=True)
            logger.info("✅ nuScenes devkit installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ Failed to install nuScenes devkit: {e}")
            return False
    
    def process_nuscenes_data(self, nusc_path, output_path=None, seq_len=10, pred_len=5):
        """
        Process nuScenes dataset for ADVANCE model.
        
        Args:
            nusc_path: Path to nuScenes dataset
            output_path: Output CSV path
            seq_len: Input sequence length
            pred_len: Prediction sequence length
        
        Returns:
            str: Path to processed data
        """
        if output_path is None:
            output_path = self.dirs['data'] / f"nusc_processed_{self.timestamp}.csv"
        
        logger.info(f"🔄 Processing nuScenes data from {nusc_path}")
        logger.info(f"📊 Output will be saved to {output_path}")
        
        # Check if nusc_processor.py exists
        processor_script = Path('nusc_processor.py')
        if not processor_script.exists():
            logger.error("❌ nusc_processor.py not found")
            return None
        
        # Run nuScenes processor
        try:
            cmd = [
                sys.executable, 'nusc_processor.py',
                '--nusc_path', str(nusc_path),
                '--output_path', str(output_path),
                '--seq_len', str(seq_len),
                '--pred_len', str(pred_len)
            ]
            
            logger.info(f"🚀 Running: {' '.join(cmd)}")
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            
            logger.info("✅ nuScenes processing completed")
            logger.info(f"📊 Output: {output_path}")
            
            return str(output_path)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ nuScenes processing failed: {e}")
            logger.error(f"Error output: {e.stderr}")
            return None
    
    def evaluate_base_model(self, test_data_path=None):
        """
        Evaluate the base model on current data.
        
        Args:
            test_data_path: Path to test data
        
        Returns:
            dict: Evaluation results
        """
        if test_data_path is None:
            test_data_path = 'data/better_mock_normalized.csv'
        
        logger.info(f"📊 Evaluating base model on {test_data_path}")
        
        try:
            # Initialize deployment
            deployment = ADVANCEDeployment(self.base_model_path)
            
            # Load test data
            from utils import MotionDataset
            dataset = MotionDataset(test_data_path, seq_len=5, pred_len=2)
            
            # Evaluate on test set
            test_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
            
            total_loss = 0.0
            total_predictions = 0
            
            deployment.model.eval()
            with torch.no_grad():
                for batch_idx, (X_batch, y_batch) in enumerate(test_loader):
                    X_batch, y_batch = X_batch.to(deployment.device), y_batch.to(deployment.device)
                    
                    # Make predictions
                    predictions = deployment.model(X_batch)
                    
                    # Calculate loss
                    if isinstance(predictions, tuple):
                        trajectories, mode_probs = predictions
                        # Use best mode for evaluation
                        best_mode = torch.argmax(mode_probs, dim=-1)
                        best_predictions = trajectories[torch.arange(trajectories.size(0)), best_mode]
                        loss = torch.nn.functional.mse_loss(best_predictions, y_batch)
                    else:
                        loss = torch.nn.functional.mse_loss(predictions, y_batch)
                    
                    total_loss += loss.item() * X_batch.size(0)
                    total_predictions += X_batch.size(0)
            
            avg_loss = total_loss / total_predictions
            rmse = np.sqrt(avg_loss)
            
            results = {
                'test_loss': avg_loss,
                'test_rmse': rmse,
                'total_predictions': total_predictions,
                'dataset': test_data_path
            }
            
            logger.info(f"📈 Base model evaluation results:")
            logger.info(f"  - Test Loss: {avg_loss:.4f}")
            logger.info(f"  - Test RMSE: {rmse:.4f}")
            logger.info(f"  - Total Predictions: {total_predictions}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Base model evaluation failed: {e}")
            return None
    
    def train_on_nuscenes(self, nusc_data_path, config=None):
        """
        Train ADVANCE model on nuScenes data.
        
        Args:
            nusc_data_path: Path to processed nuScenes data
            config: Training configuration
        
        Returns:
            str: Path to trained model
        """
        if config is None:
            # Use default configuration that matches the dataset
            config = {
                'model_type': 'advanced_transformer',
                'data_path': nusc_data_path,
                'seq_len': 5,  # Updated to match dataset
                'pred_len': 2,  # Updated to match dataset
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
            }
        
        logger.info(f"🎯 Training ADVANCE model on nuScenes data: {nusc_data_path}")
        
        try:
            # Create trainer
            trainer = AdvancedMotionPredictionTrainer(config)
            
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
            
            # Save model
            model_path = f"models/{config['model_type']}_nusc.pth"
            torch.save(trainer.model.state_dict(), model_path)
            
            logger.info(f"✅ Training completed! Model saved to: {model_path}")
            return model_path
            
        except Exception as e:
            logger.error(f"❌ Training failed: {e}")
            return None
    
    def compare_models(self, base_model_path, nusc_model_path, test_data_path=None):
        """
        Compare base model with nuScenes-trained model.
        
        Args:
            base_model_path: Path to base model
            nusc_model_path: Path to nuScenes-trained model
            test_data_path: Path to test data
        
        Returns:
            dict: Comparison results
        """
        if test_data_path is None:
            test_data_path = 'data/better_mock_normalized.csv'
        
        logger.info("🔍 Comparing base model vs nuScenes-trained model")
        
        try:
            # Evaluate base model
            base_results = self.evaluate_base_model(test_data_path)
            
            # Evaluate nuScenes model
            nusc_deployment = ADVANCEDeployment(nusc_model_path)
            nusc_results = nusc_deployment.evaluate()
            
            comparison = {
                'base_model': {
                    'path': base_model_path,
                    'results': base_results
                },
                'nusc_model': {
                    'path': nusc_model_path,
                    'results': nusc_results
                },
                'improvement': {
                    'loss_reduction': ((base_results['test_loss'] - nusc_results['test_loss']) / base_results['test_loss']) * 100,
                    'rmse_reduction': ((base_results['test_rmse'] - nusc_results['test_rmse']) / base_results['test_rmse']) * 100
                }
            }
            
            logger.info("📊 Model Comparison Results:")
            logger.info(f"  - Base Model RMSE: {base_results['test_rmse']:.4f}")
            logger.info(f"  - nuScenes Model RMSE: {nusc_results['test_rmse']:.4f}")
            logger.info(f"  - RMSE Improvement: {comparison['improvement']['rmse_reduction']:.2f}%")
            
            return comparison
            
        except Exception as e:
            logger.error(f"❌ Model comparison failed: {e}")
            return None
    
    def create_scaling_report(self, results, output_path=None):
        """
        Create comprehensive scaling report.
        
        Args:
            results: Scaling results
            output_path: Output report path
        """
        if output_path is None:
            output_path = self.dirs['results'] / f"scaling_report_{self.timestamp}.json"
        
        logger.info(f"📝 Creating scaling report: {output_path}")
        
        report = {
            'timestamp': self.timestamp,
            'scaling_results': results,
            'summary': {
                'status': 'completed' if results else 'failed',
                'base_model_performance': results.get('base_evaluation', {}),
                'nuscenes_model_performance': results.get('nusc_evaluation', {}),
                'improvement': results.get('improvement', {}),
                'recommendations': self._generate_recommendations(results)
            }
        }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"✅ Scaling report saved to {output_path}")
        
        return str(output_path)
    
    def _generate_recommendations(self, results):
        """Generate recommendations based on scaling results."""
        recommendations = []
        
        if not results:
            recommendations.append("Scaling process failed - check logs for errors")
            return recommendations
        
        # Performance recommendations
        if 'improvement' in results:
            improvement = results['improvement']
            if improvement.get('rmse_reduction', 0) > 10:
                recommendations.append("Significant improvement achieved - proceed with nuScenes model")
            elif improvement.get('rmse_reduction', 0) > 0:
                recommendations.append("Modest improvement - consider fine-tuning hyperparameters")
            else:
                recommendations.append("No improvement detected - investigate data quality or model architecture")
        
        # Data recommendations
        recommendations.append("Consider data augmentation techniques for better generalization")
        recommendations.append("Implement cross-validation for robust evaluation")
        recommendations.append("Monitor model performance on different object categories")
        
        # Deployment recommendations
        recommendations.append("Optimize model for real-time inference (<50ms)")
        recommendations.append("Implement uncertainty quantification for safety")
        recommendations.append("Test on diverse real-world scenarios")
        
        return recommendations

def main():
    """Main scaling function."""
    parser = argparse.ArgumentParser(description='Scale ADVANCE model to nuScenes dataset')
    parser.add_argument('--nusc_path', type=str, required=True,
                       help='Path to nuScenes dataset')
    parser.add_argument('--base_model', type=str, default='models/advanced_transformer_best.pth',
                       help='Path to base trained model')
    parser.add_argument('--output_dir', type=str, default='scaled_results',
                       help='Output directory for scaling results')
    parser.add_argument('--seq_len', type=int, default=5,  # Updated to match dataset
                       help='Input sequence length')
    parser.add_argument('--pred_len', type=int, default=2,  # Updated to match dataset
                       help='Prediction sequence length')
    parser.add_argument('--skip_processing', action='store_true',
                       help='Skip nuScenes processing (use existing processed data)')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip model training (use existing trained model)')
    parser.add_argument('--skip_nuscenes_check', action='store_true',
                       help='Skip nuScenes devkit check (for synthetic data)')
    
    args = parser.parse_args()
    
    # Initialize scaler
    scaler = ADVANCEScaler(args.base_model)
    
    # Check nuScenes availability (skip if synthetic data)
    if not args.skip_nuscenes_check:
        if not scaler.check_nuscenes_availability():
            logger.info("🔧 Attempting to install nuScenes...")
            if not scaler.install_nuscenes():
                logger.error("❌ Failed to install nuScenes. Please install manually.")
                return
    else:
        logger.info("⏭️ Skipping nuScenes devkit check (synthetic data mode)")
    
    # Process nuScenes data
    nusc_data_path = None
    if not args.skip_processing:
        nusc_data_path = scaler.process_nuscenes_data(
            args.nusc_path, 
            seq_len=args.seq_len, 
            pred_len=args.pred_len
        )
        
        if nusc_data_path is None:
            logger.error("❌ Failed to process nuScenes data")
            return
    else:
        # Use existing processed data
        nusc_data_path = args.nusc_path
        if not Path(nusc_data_path).exists():
            logger.error(f"❌ Processed data not found: {nusc_data_path}")
            return
    
    logger.info(f"✅ Using dataset: {nusc_data_path}")
    
    # Evaluate base model
    logger.info("📊 Evaluating base model...")
    base_evaluation = scaler.evaluate_base_model()
    
    # Train on nuScenes data
    nusc_model_path = None
    if not args.skip_training:
        nusc_model_path = scaler.train_on_nuscenes(nusc_data_path)
        
        if nusc_model_path is None:
            logger.error("❌ Failed to train on nuScenes data")
            return
    else:
        # Use existing trained model
        nusc_model_path = 'models/advanced_transformer_nusc.pth'
        if not Path(nusc_model_path).exists():
            logger.error(f"❌ Trained model not found: {nusc_model_path}")
            return
    
    # Compare models
    logger.info("🔍 Comparing models...")
    comparison = scaler.compare_models(
        args.base_model, 
        nusc_model_path
    )
    
    # Create scaling report
    results = {
        'base_evaluation': base_evaluation,
        'nusc_evaluation': comparison.get('nusc_model', {}).get('results', {}) if comparison else {},
        'improvement': comparison.get('improvement', {}) if comparison else {},
        'data_path': nusc_data_path,
        'nusc_model_path': nusc_model_path
    }
    
    report_path = scaler.create_scaling_report(results)
    
    logger.info("🎯 Scaling process completed!")
    logger.info(f"📊 Results saved to: {report_path}")
    logger.info(f"📈 Model improvement: {results.get('improvement', {}).get('rmse_reduction', 0):.2f}%")

if __name__ == "__main__":
    main()
