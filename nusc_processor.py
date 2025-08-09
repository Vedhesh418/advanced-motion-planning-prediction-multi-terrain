#!/usr/bin/env python3
"""
🔄 nuScenes Data Processor for ADVANCE Model
Processes nuScenes dataset for motion prediction training.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import logging
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from nuscenes import NuScenes
    from nuscenes.utils.data_classes import Box
    from nuscenes.utils.geometry_utils import view_points
    NUSCENES_AVAILABLE = True
except ImportError:
    logger.warning("nuScenes devkit not installed. Install with: pip install nuscenes-devkit")
    NUSCENES_AVAILABLE = False

class NuScenesProcessor:
    """Processor for nuScenes dataset to ADVANCE format."""
    
    def __init__(self, nusc_path, version='v1.0-trainval'):
        """
        Initialize nuScenes processor.
        
        Args:
            nusc_path: Path to nuScenes dataset
            version: Dataset version
        """
        if not NUSCENES_AVAILABLE:
            raise ImportError("nuScenes devkit not installed. Install with: pip install nuscenes-devkit")
        
        self.nusc_path = Path(nusc_path)
        self.version = version
        self.nusc = NuScenes(version=version, dataroot=str(nusc_path), verbose=True)
        
        logger.info(f"✅ Loaded nuScenes dataset: {version}")
        logger.info(f"📊 Dataset contains {len(self.nusc.scene)} scenes")
        
    def extract_trajectory_data(self, scene_token, seq_len=10, pred_len=5, min_velocity=0.5):
        """
        Extract trajectory data from a scene.
        
        Args:
            scene_token: Scene token
            seq_len: Input sequence length
            pred_len: Prediction sequence length
            min_velocity: Minimum velocity threshold
        
        Returns:
            list: List of trajectory data
        """
        scene = self.nusc.get('scene', scene_token)
        scene_name = scene['name']
        
        # Get all samples in the scene
        sample = self.nusc.get('sample', scene['first_sample_token'])
        samples = [sample]
        
        while sample['next']:
            sample = self.nusc.get('sample', sample['next'])
            samples.append(sample)
        
        logger.info(f"📹 Processing scene {scene_name} with {len(samples)} samples")
        
        trajectory_data = []
        
        # Process each sample in the scene
        for sample_idx, sample in enumerate(tqdm(samples, desc=f"Scene {scene_name}")):
            # Get annotations for this sample
            annotations = sample['anns']
            
            # Process each annotation (object)
            for ann_token in annotations:
                ann = self.nusc.get('sample_annotation', ann_token)
                
                # Only process vehicles, pedestrians, and bicycles
                if ann['category_name'] not in ['vehicle.car', 'vehicle.truck', 'vehicle.bus', 
                                               'vehicle.emergency.police', 'vehicle.emergency.ambulance',
                                               'human.pedestrian.adult', 'human.pedestrian.child', 
                                               'human.pedestrian.wheelchair', 'human.pedestrian.stroller',
                                               'human.pedestrian.personal_mobility', 'human.pedestrian.police_officer',
                                               'human.pedestrian.construction_worker', 'cycle.with_rider',
                                               'cycle.without_rider', 'human.pedestrian.motorcyclist']:
                    continue
                
                # Extract trajectory for this object
                obj_trajectory = self._extract_object_trajectory(sample_idx, samples, ann, seq_len, pred_len, min_velocity)
                
                if obj_trajectory:
                    trajectory_data.append(obj_trajectory)
        
        return trajectory_data
    
    def _extract_object_trajectory(self, start_idx, samples, ann, seq_len, pred_len, min_velocity):
        """
        Extract trajectory for a specific object.
        
        Args:
            start_idx: Starting sample index
            samples: List of samples
            ann: Annotation
            seq_len: Input sequence length
            pred_len: Prediction sequence length
            min_velocity: Minimum velocity threshold
        
        Returns:
            dict: Trajectory data or None if insufficient data
        """
        obj_trajectory = []
        current_ann = ann
        
        # Extract trajectory over multiple samples
        for sample_idx in range(start_idx, min(start_idx + seq_len + pred_len, len(samples))):
            sample = samples[sample_idx]
            
            # Find annotation for this object in this sample
            sample_ann = None
            for sample_ann_token in sample['anns']:
                sample_ann_data = self.nusc.get('sample_annotation', sample_ann_token)
                if sample_ann_data['instance_token'] == current_ann['instance_token']:
                    sample_ann = sample_ann_data
                    break
            
            if sample_ann is None:
                break
            
            # Extract position and velocity
            position = sample_ann['translation'][:2]  # [x, y]
            velocity = sample_ann['velocity'][:2] if 'velocity' in sample_ann else [0.0, 0.0]
            
            # Check velocity threshold
            velocity_magnitude = np.linalg.norm(velocity)
            if velocity_magnitude < min_velocity:
                break
            
            obj_trajectory.append({
                'x': position[0],
                'y': position[1],
                'vx': velocity[0],
                'vy': velocity[1],
                'timestamp': sample['timestamp'],
                'category': sample_ann['category_name']
            })
        
        # Check if we have enough data
        if len(obj_trajectory) < seq_len + pred_len:
            return None
        
        # Convert to numpy arrays
        trajectory = np.array([[p['x'], p['y'], p['vx'], p['vy']] for p in obj_trajectory])
        
        # Create sequences
        sequences = []
        for i in range(len(trajectory) - seq_len - pred_len + 1):
            input_seq = trajectory[i:i+seq_len]
            target_seq = trajectory[i+seq_len:i+seq_len+pred_len, :2]  # Only x, y for targets
            
            sequences.append({
                'input_sequence': input_seq,
                'target_sequence': target_seq,
                'category': obj_trajectory[0]['category'],
                'instance_token': current_ann['instance_token']
            })
        
        return sequences
    
    def process_dataset(self, output_path, seq_len=10, pred_len=5, min_velocity=0.5):
        """
        Process entire nuScenes dataset.
        
        Args:
            output_path: Output CSV file path
            seq_len: Input sequence length
            pred_len: Prediction sequence length
            min_velocity: Minimum velocity threshold
        
        Returns:
            pd.DataFrame: Processed dataset
        """
        logger.info("🔄 Starting nuScenes dataset processing...")
        
        all_sequences = []
        
        # Process each scene
        for scene in tqdm(self.nusc.scene, desc="Processing scenes"):
            scene_sequences = self.extract_trajectory_data(
                scene['token'], seq_len, seq_len, min_velocity
            )
            
            for sequence in scene_sequences:
                if sequence:  # Check if sequence is not None
                    all_sequences.extend(sequence)
        
        logger.info(f"✅ Extracted {len(all_sequences)} trajectory sequences")
        
        # Convert to DataFrame
        processed_data = []
        for i, sequence in enumerate(all_sequences):
            # Flatten input sequence
            input_seq = sequence['input_sequence']
            target_seq = sequence['target_sequence']
            
            # Create row data
            row_data = {}
            
            # Input sequence columns
            for t in range(seq_len):
                row_data[f'x{t}_x'] = input_seq[t, 0]
                row_data[f'x{t}_y'] = input_seq[t, 1]
                row_data[f'x{t}_vx'] = input_seq[t, 2]
                row_data[f'x{t}_vy'] = input_seq[t, 3]
            
            # Target sequence columns
            for t in range(pred_len):
                row_data[f'y{t}_x'] = target_seq[t, 0]
                row_data[f'y{t}_y'] = target_seq[t, 1]
            
            # Metadata
            row_data['sequence_id'] = i
            row_data['category'] = sequence['category']
            row_data['instance_token'] = sequence['instance_token']
            
            processed_data.append(row_data)
        
        # Create DataFrame
        df = pd.DataFrame(processed_data)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        logger.info(f"💾 Processed data saved to {output_path}")
        logger.info(f"📊 Dataset shape: {df.shape}")
        
        return df
    
    def get_dataset_stats(self, df):
        """
        Get dataset statistics.
        
        Args:
            df: Processed DataFrame
        
        Returns:
            dict: Dataset statistics
        """
        stats = {
            'total_sequences': len(df),
            'categories': df['category'].value_counts().to_dict(),
            'unique_instances': df['instance_token'].nunique(),
            'input_features': ['x', 'y', 'vx', 'vy'],
            'target_features': ['x', 'y']
        }
        
        return stats

def main():
    """Main function for nuScenes processing."""
    parser = argparse.ArgumentParser(description='Process nuScenes dataset for ADVANCE model')
    parser.add_argument('--nusc_path', type=str, required=True,
                       help='Path to nuScenes dataset')
    parser.add_argument('--output_path', type=str, default='data/nusc_processed.csv',
                       help='Output CSV file path')
    parser.add_argument('--version', type=str, default='v1.0-trainval',
                       help='nuScenes dataset version')
    parser.add_argument('--seq_len', type=int, default=10,
                       help='Input sequence length')
    parser.add_argument('--pred_len', type=int, default=5,
                       help='Prediction sequence length')
    parser.add_argument('--min_velocity', type=float, default=0.5,
                       help='Minimum velocity threshold')
    parser.add_argument('--stats_only', action='store_true',
                       help='Only show dataset statistics')
    
    args = parser.parse_args()
    
    # Check if nuScenes is available
    if not NUSCENES_AVAILABLE:
        logger.error("❌ nuScenes devkit not installed!")
        logger.info("💡 Install with: pip install nuscenes-devkit")
        return
    
    # Initialize processor
    try:
        processor = NuScenesProcessor(args.nusc_path, args.version)
    except Exception as e:
        logger.error(f"❌ Failed to initialize nuScenes processor: {e}")
        return
    
    # Process dataset
    if args.stats_only:
        # Show dataset statistics
        logger.info("📊 nuScenes Dataset Statistics:")
        logger.info(f"  - Total scenes: {len(processor.nusc.scene)}")
        logger.info(f"  - Total samples: {len(processor.nusc.sample)}")
        logger.info(f"  - Total annotations: {len(processor.nusc.sample_annotation)}")
        
        # Show available categories
        categories = set()
        for ann in processor.nusc.sample_annotation:
            categories.add(ann['category_name'])
        
        logger.info(f"  - Available categories: {len(categories)}")
        for cat in sorted(categories):
            logger.info(f"    - {cat}")
    else:
        # Process dataset
        logger.info("🚀 Starting nuScenes dataset processing...")
        
        try:
            df = processor.process_dataset(
                args.output_path,
                seq_len=args.seq_len,
                pred_len=args.pred_len,
                min_velocity=args.min_velocity
            )
            
            # Show statistics
            stats = processor.get_dataset_stats(df)
            logger.info("📊 Processing Statistics:")
            for key, value in stats.items():
                logger.info(f"  - {key}: {value}")
            
            logger.info(f"✅ Processing completed! Data saved to {args.output_path}")
            
        except Exception as e:
            logger.error(f"❌ Processing failed: {e}")
            return

if __name__ == "__main__":
    main()
