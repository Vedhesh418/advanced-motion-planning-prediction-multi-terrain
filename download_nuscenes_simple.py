#!/usr/bin/env python3
"""
🚀 Simple nuScenes Dataset Downloader for ADVANCE Model
Downloads and processes nuScenes dataset with fallback to synthetic data.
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
from tqdm import tqdm
import random
import requests
import tarfile

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleNuScenesDownloader:
    """Simple downloader for nuScenes dataset."""
    
    def __init__(self, download_dir='nuScenes'):
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)
        
        # nuScenes mini dataset URL (smaller, faster download)
        self.mini_url = "https://www.nuscenes.org/data/v1.0-mini.tgz"
        
        logger.info(f"🎯 Initialized SimpleNuScenesDownloader in {self.download_dir}")
    
    def download_nuscenes_mini(self):
        """Download nuScenes mini dataset."""
        try:
            # Check if already downloaded
            mini_file = self.download_dir / "v1.0-mini.tgz"
            if mini_file.exists():
                logger.info(f"✅ nuScenes mini dataset already exists: {mini_file}")
                return self.extract_mini_dataset(mini_file)
            
            logger.info("📥 Downloading nuScenes mini dataset (3.3GB)...")
            logger.info("⚠️ This may take several minutes depending on your internet connection.")
            
            # Download with progress
            response = requests.get(self.mini_url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(mini_file, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            logger.info(f"✅ Download completed: {mini_file}")
            return self.extract_mini_dataset(mini_file)
            
        except Exception as e:
            logger.error(f"❌ Failed to download nuScenes: {e}")
            logger.info("💡 Falling back to synthetic dataset generation...")
            return None
    
    def extract_mini_dataset(self, filename):
        """Extract nuScenes mini dataset."""
        try:
            logger.info(f"🔍 Extracting {filename}...")
            
            with tarfile.open(filename, 'r:gz') as tar:
                tar.extractall(self.download_dir)
            
            # Find extracted directory
            extracted_dir = None
            for item in self.download_dir.iterdir():
                if item.is_dir() and 'v1.0-mini' in item.name:
                    extracted_dir = item
                    break
            
            if extracted_dir:
                logger.info(f"✅ Dataset extracted to: {extracted_dir}")
                return extracted_dir
            else:
                logger.error("❌ Could not find extracted dataset directory")
                return None
                
        except Exception as e:
            logger.error(f"❌ Failed to extract dataset: {e}")
            return None

class NuScenesProcessor:
    """Processor for nuScenes dataset."""
    
    def __init__(self, dataset_path=None):
        self.dataset_path = Path(dataset_path) if dataset_path else None
        logger.info(f"🎯 Initialized NuScenesProcessor")
    
    def generate_synthetic_nuscenes(self, num_sequences=10000, seq_len=10, pred_len=5):
        """
        Generate synthetic nuScenes-like dataset.
        
        Args:
            num_sequences: Number of sequences to generate
            seq_len: Input sequence length
            pred_len: Prediction sequence length
        
        Returns:
            str: Path to generated dataset
        """
        logger.info(f"🔄 Generating {num_sequences} synthetic nuScenes-like trajectories...")
        
        data_rows = []
        trajectory_types = ['vehicle', 'pedestrian', 'bicycle']
        
        for i in tqdm(range(num_sequences), desc="Generating trajectories"):
            trajectory_type = random.choice(trajectory_types)
            trajectory = self._generate_trajectory(trajectory_type, seq_len, pred_len)
            
            row = {}
            
            # Input sequence (x0_x, x0_y, x0_vx, x0_vy, ..., x{seq_len-1}_x, ...)
            for t in range(seq_len):
                row[f'x{t}_x'] = trajectory['input_sequence'][t, 0]
                row[f'x{t}_y'] = trajectory['input_sequence'][t, 1]
                row[f'x{t}_vx'] = trajectory['input_sequence'][t, 2]
                row[f'x{t}_vy'] = trajectory['input_sequence'][t, 3]
            
            # Target sequence (y0_x, y0_y, ..., y{pred_len-1}_x, y{pred_len-1}_y)
            for t in range(pred_len):
                row[f'y{t}_x'] = trajectory['target_sequence'][t, 0]
                row[f'y{t}_y'] = trajectory['target_sequence'][t, 1]
            
            # Add metadata
            row['trajectory_type'] = trajectory_type
            row['sequence_id'] = i
            
            data_rows.append(row)
        
        # Create DataFrame and save
        df = pd.DataFrame(data_rows)
        
        # Create output directory
        output_dir = Path('data')
        output_dir.mkdir(exist_ok=True)
        
        output_path = output_dir / 'nusc_processed.csv'
        df.to_csv(output_path, index=False)
        
        logger.info(f"✅ Synthetic nuScenes dataset saved to: {output_path}")
        logger.info(f"📊 Dataset stats: {len(df)} sequences")
        
        self._print_dataset_stats(df)
        
        return str(output_path)
    
    def _generate_trajectory(self, trajectory_type, seq_len, pred_len):
        """Generate trajectory based on type."""
        if trajectory_type == 'vehicle':
            return self._generate_vehicle_trajectory(seq_len, pred_len)
        elif trajectory_type == 'pedestrian':
            return self._generate_pedestrian_trajectory(seq_len, pred_len)
        elif trajectory_type == 'bicycle':
            return self._generate_bicycle_trajectory(seq_len, pred_len)
        else:
            return self._generate_vehicle_trajectory(seq_len, pred_len)
    
    def _generate_vehicle_trajectory(self, seq_len, pred_len):
        """Generate vehicle-like trajectory."""
        # Start position
        start_x = np.random.uniform(0.1, 0.9)
        start_y = np.random.uniform(0.1, 0.9)
        
        # Velocity (realistic vehicle speeds)
        start_vx = np.random.uniform(-0.1, 0.1)
        start_vy = np.random.uniform(-0.1, 0.1)
        
        input_sequence = []
        target_sequence = []
        
        current_x, current_y = start_x, start_y
        current_vx, current_vy = start_vx, start_vy
        
        # Generate input sequence
        for _ in range(seq_len):
            # Add realistic motion patterns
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
        for _ in range(pred_len):
            current_vx += np.random.normal(0, 0.01)
            current_vy += np.random.normal(0, 0.01)
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            target_sequence.append([current_x, current_y])
        
        return {
            'input_sequence': np.array(input_sequence),
            'target_sequence': np.array(target_sequence)
        }
    
    def _generate_pedestrian_trajectory(self, seq_len, pred_len):
        """Generate pedestrian-like trajectory."""
        # Pedestrians move slower with more random motion
        start_x = np.random.uniform(0.1, 0.9)
        start_y = np.random.uniform(0.1, 0.9)
        
        start_vx = np.random.uniform(-0.05, 0.05)
        start_vy = np.random.uniform(-0.05, 0.05)
        
        input_sequence = []
        target_sequence = []
        
        current_x, current_y = start_x, start_y
        current_vx, current_vy = start_vx, start_vy
        
        # Generate input sequence
        for _ in range(seq_len):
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
        
        # Generate target sequence
        for _ in range(pred_len):
            current_vx += np.random.normal(0, 0.02)
            current_vy += np.random.normal(0, 0.02)
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            target_sequence.append([current_x, current_y])
        
        return {
            'input_sequence': np.array(input_sequence),
            'target_sequence': np.array(target_sequence)
        }
    
    def _generate_bicycle_trajectory(self, seq_len, pred_len):
        """Generate bicycle-like trajectory."""
        # Bicycles move at medium speed with some curvature
        start_x = np.random.uniform(0.1, 0.9)
        start_y = np.random.uniform(0.1, 0.9)
        
        start_vx = np.random.uniform(-0.08, 0.08)
        start_vy = np.random.uniform(-0.08, 0.08)
        
        input_sequence = []
        target_sequence = []
        
        current_x, current_y = start_x, start_y
        current_vx, current_vy = start_vx, start_vy
        
        # Generate input sequence
        for _ in range(seq_len):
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
        
        # Generate target sequence
        for _ in range(pred_len):
            current_vx += np.random.normal(0, 0.015)
            current_vy += np.random.normal(0, 0.015)
            
            current_x += current_vx
            current_y += current_vy
            
            current_x = np.clip(current_x, 0, 1)
            current_y = np.clip(current_y, 0, 1)
            
            target_sequence.append([current_x, current_y])
        
        return {
            'input_sequence': np.array(input_sequence),
            'target_sequence': np.array(target_sequence)
        }
    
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
    """Main function."""
    parser = argparse.ArgumentParser(description='Download and process nuScenes dataset')
    parser.add_argument('--num_sequences', type=int, default=10000,
                       help='Number of sequences to generate (for synthetic data)')
    parser.add_argument('--seq_len', type=int, default=5,
                       help='Input sequence length')
    parser.add_argument('--pred_len', type=int, default=2,
                       help='Prediction sequence length')
    parser.add_argument('--synthetic_only', action='store_true',
                       help='Generate synthetic data only (skip download)')
    
    args = parser.parse_args()
    
    if args.synthetic_only:
        logger.info("🎯 Generating synthetic nuScenes dataset only...")
        processor = NuScenesProcessor()
        output_path = processor.generate_synthetic_nuscenes(
            num_sequences=args.num_sequences,
            seq_len=args.seq_len,
            pred_len=args.pred_len
        )
    else:
        logger.info("🎯 Attempting to download real nuScenes dataset...")
        
        # Try to download real dataset
        downloader = SimpleNuScenesDownloader()
        dataset_path = downloader.download_nuscenes_mini()
        
        if dataset_path:
            logger.info(f"✅ Successfully downloaded nuScenes dataset: {dataset_path}")
            logger.info("💡 Real dataset downloaded! You can now process it with the full nuScenes devkit.")
        else:
            logger.info("⚠️ Failed to download real dataset, generating synthetic data...")
            processor = NuScenesProcessor()
            output_path = processor.generate_synthetic_nuscenes(
                num_sequences=args.num_sequences,
                seq_len=args.seq_len,
                pred_len=args.pred_len
            )
    
    logger.info("\n🎯 Dataset preparation completed!")
    logger.info("🚀 You can now use the dataset with:")
    logger.info(f"   python scale_to_nuscenes.py --nusc_path data/nusc_processed.csv")

if __name__ == "__main__":
    main()

