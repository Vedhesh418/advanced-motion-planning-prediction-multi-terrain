#!/usr/bin/env python3
"""
🚀 Create Mock nuScenes-like Dataset for ADVANCE Model Scaling
Generates a large-scale synthetic dataset similar to nuScenes for scaling experiments.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
import logging
from tqdm import tqdm
import random

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MockNuScenesGenerator:
    """Generator for mock nuScenes-like dataset."""
    
    def __init__(self, num_sequences=5000, seq_len=10, pred_len=5):
        """
        Initialize mock nuScenes generator.
        
        Args:
            num_sequences: Number of sequences to generate
            seq_len: Input sequence length
            pred_len: Prediction sequence length
        """
        self.num_sequences = num_sequences
        self.seq_len = seq_len
        self.pred_len = pred_len
        
        # Create data directory
        Path('data').mkdir(exist_ok=True)
        
        logger.info(f"🎯 Initialized MockNuScenesGenerator with {num_sequences} sequences")
    
    def generate_trajectory(self, trajectory_type='vehicle'):
        """
        Generate a realistic trajectory based on type.
        
        Args:
            trajectory_type: Type of trajectory ('vehicle', 'pedestrian', 'bicycle')
        
        Returns:
            tuple: (input_sequence, target_sequence)
        """
        if trajectory_type == 'vehicle':
            return self._generate_vehicle_trajectory()
        elif trajectory_type == 'pedestrian':
            return self._generate_pedestrian_trajectory()
        elif trajectory_type == 'bicycle':
            return self._generate_bicycle_trajectory()
        else:
            return self._generate_vehicle_trajectory()
    
    def _generate_vehicle_trajectory(self):
        """Generate vehicle-like trajectory."""
        # Start position (normalized coordinates)
        start_x = np.random.uniform(0.1, 0.9)
        start_y = np.random.uniform(0.1, 0.9)
        
        # Velocity (realistic vehicle speeds)
        start_vx = np.random.uniform(-0.1, 0.1)
        start_vy = np.random.uniform(-0.1, 0.1)
        
        # Generate input sequence
        input_sequence = []
        current_x, current_y = start_x, start_y
        current_vx, current_vy = start_vx, start_vy
        
        for _ in range(self.seq_len):
            # Add some realistic motion patterns
            acceleration_x = np.random.normal(0, 0.02)
            acceleration_y = np.random.normal(0, 0.02)
            
            current_vx += acceleration_x
            current_vy += acceleration_y
            
            # Dampen velocity
            current_vx *= 0.95
            current_vy *= 0.95
            
            current_x += current_vx
            current_y += current_vy
            
            # Ensure coordinates stay within bounds
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            input_sequence.append([current_x, current_y, current_vx, current_vy])
        
        # Generate target sequence
        target_sequence = []
        for _ in range(self.pred_len):
            # Predict future positions
            current_vx += np.random.normal(0, 0.01)
            current_vy += np.random.normal(0, 0.01)
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            target_sequence.append([current_x, current_y])
        
        return np.array(input_sequence), np.array(target_sequence)
    
    def _generate_pedestrian_trajectory(self):
        """Generate pedestrian-like trajectory."""
        # Pedestrians move slower with more random motion
        start_x = np.random.uniform(0.1, 0.9)
        start_y = np.random.uniform(0.1, 0.9)
        
        start_vx = np.random.uniform(-0.05, 0.05)
        start_vy = np.random.uniform(-0.05, 0.05)
        
        input_sequence = []
        current_x, current_y = start_x, start_y
        current_vx, current_vy = start_vx, start_vy
        
        for _ in range(self.seq_len):
            # More random motion for pedestrians
            acceleration_x = np.random.normal(0, 0.03)
            acceleration_y = np.random.normal(0, 0.03)
            
            current_vx += acceleration_x
            current_vy += acceleration_y
            
            current_vx *= 0.9  # More damping for pedestrians
            current_vy *= 0.9
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            input_sequence.append([current_x, current_y, current_vx, current_vy])
        
        target_sequence = []
        for _ in range(self.pred_len):
            current_vx += np.random.normal(0, 0.02)
            current_vy += np.random.normal(0, 0.02)
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            target_sequence.append([current_x, current_y])
        
        return np.array(input_sequence), np.array(target_sequence)
    
    def _generate_bicycle_trajectory(self):
        """Generate bicycle-like trajectory."""
        # Bicycles move at medium speed with some curvature
        start_x = np.random.uniform(0.1, 0.9)
        start_y = np.random.uniform(0.1, 0.9)
        
        start_vx = np.random.uniform(-0.08, 0.08)
        start_vy = np.random.uniform(-0.08, 0.08)
        
        input_sequence = []
        current_x, current_y = start_x, start_y
        current_vx, current_vy = start_vx, start_vy
        
        for _ in range(self.seq_len):
            # Bicycle motion with some curvature
            acceleration_x = np.random.normal(0, 0.025)
            acceleration_y = np.random.normal(0, 0.025)
            
            current_vx += acceleration_x
            current_vy += acceleration_y
            
            current_vx *= 0.92  # Moderate damping for bicycles
            current_vy *= 0.92
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            input_sequence.append([current_x, current_y, current_vx, current_vy])
        
        target_sequence = []
        for _ in range(self.pred_len):
            current_vx += np.random.normal(0, 0.015)
            current_vy += np.random.normal(0, 0.015)
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            target_sequence.append([current_x, current_y])
        
        return np.array(input_sequence), np.array(target_sequence)
    
    def generate_dataset(self, output_path='data/mock_nusc_processed.csv'):
        """
        Generate the complete mock nuScenes dataset.
        
        Args:
            output_path: Path to save the generated dataset
        
        Returns:
            str: Path to generated dataset
        """
        logger.info(f"🔄 Generating {self.num_sequences} sequences...")
        
        data_rows = []
        trajectory_types = ['vehicle', 'pedestrian', 'bicycle']
        
        for i in tqdm(range(self.num_sequences), desc="Generating trajectories"):
            # Randomly select trajectory type
            trajectory_type = random.choice(trajectory_types)
            
            # Generate trajectory
            input_seq, target_seq = self.generate_trajectory(trajectory_type)
            
            # Flatten sequences for CSV format
            row = {}
            
            # Input sequence (x0_x, x0_y, x0_vx, x0_vy, ..., x{seq_len-1}_x, ...)
            for t in range(self.seq_len):
                row[f'x{t}_x'] = input_seq[t, 0]
                row[f'x{t}_y'] = input_seq[t, 1]
                row[f'x{t}_vx'] = input_seq[t, 2]
                row[f'x{t}_vy'] = input_seq[t, 3]
            
            # Target sequence (y0_x, y0_y, ..., y{pred_len-1}_x, y{pred_len-1}_y)
            for t in range(self.pred_len):
                row[f'y{t}_x'] = target_seq[t, 0]
                row[f'y{t}_y'] = target_seq[t, 1]
            
            # Add metadata
            row['trajectory_type'] = trajectory_type
            row['sequence_id'] = i
            
            data_rows.append(row)
        
        # Create DataFrame
        df = pd.DataFrame(data_rows)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        
        logger.info(f"✅ Generated dataset saved to: {output_path}")
        logger.info(f"📊 Dataset stats: {len(df)} sequences, {len(df.columns)} features")
        
        # Print sample statistics
        self._print_dataset_stats(df)
        
        return output_path
    
    def _print_dataset_stats(self, df):
        """Print dataset statistics."""
        logger.info("\n📈 Dataset Statistics:")
        logger.info(f"  Total sequences: {len(df)}")
        logger.info(f"  Vehicle trajectories: {len(df[df['trajectory_type'] == 'vehicle'])}")
        logger.info(f"  Pedestrian trajectories: {len(df[df['trajectory_type'] == 'pedestrian'])}")
        logger.info(f"  Bicycle trajectories: {len(df[df['trajectory_type'] == 'bicycle'])}")
        
        # Feature statistics
        feature_cols = [col for col in df.columns if col.startswith('x') or col.startswith('y')]
        logger.info(f"  Features per sequence: {len(feature_cols)}")
        logger.info(f"  Input features: {len([col for col in feature_cols if col.startswith('x')])}")
        logger.info(f"  Target features: {len([col for col in feature_cols if col.startswith('y')])}")

def main():
    """Main function to generate mock nuScenes dataset."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate mock nuScenes dataset')
    parser.add_argument('--num_sequences', type=int, default=5000,
                       help='Number of sequences to generate')
    parser.add_argument('--seq_len', type=int, default=10,
                       help='Input sequence length')
    parser.add_argument('--pred_len', type=int, default=5,
                       help='Prediction sequence length')
    parser.add_argument('--output_path', type=str, default='data/mock_nusc_processed.csv',
                       help='Output path for generated dataset')
    
    args = parser.parse_args()
    
    # Generate dataset
    generator = MockNuScenesGenerator(
        num_sequences=args.num_sequences,
        seq_len=args.seq_len,
        pred_len=args.pred_len
    )
    
    output_path = generator.generate_dataset(args.output_path)
    
    print(f"\n🎯 Mock nuScenes dataset generated successfully!")
    print(f"📁 Location: {output_path}")
    print(f"📊 Size: {args.num_sequences} sequences")
    print(f"🔗 Use with: python scale_to_nuscenes.py --skip_processing --nusc_path {output_path}")

if __name__ == "__main__":
    main()

