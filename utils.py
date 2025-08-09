import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

def load_sequence_data(file_path, seq_len=5, pred_len=2, filter_type='vehicle'):
    df = pd.read_csv(file_path)
    df = df[df['type'] == filter_type]

    object_ids = [0]  # Treat all data as one object

    X, y = [], []

    for obj_id in object_ids:
        obj_df = df[df['object_id'] == obj_id].sort_values('frame')
        data = obj_df[['x', 'y', 'vx', 'vy']].values

        for i in range(len(data) - seq_len - pred_len + 1):
            X.append(data[i:i+seq_len])
            y.append(data[i+seq_len:i+seq_len+pred_len, :2])  # Predict only x, y

    return np.array(X), np.array(y)

class MotionDataset(Dataset):
    def __init__(self, file_path, seq_len=5, pred_len=2, filter_type='vehicle'):
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Load full CSV once
        df = pd.read_csv(file_path)
        self.samples = []

        # Check data format and load accordingly
        if 'x0_x' in df.columns:
            # Format 2: Pre-processed sequences (better_mock_normalized.csv)
            # Columns: x0_x, x0_y, x0_vx, x0_vy, x1_x, x1_y, x1_vx, x1_vy, ..., y0_x, y0_y, y1_x, y1_y
            self._load_preprocessed_format(df)
        elif 'x' in df.columns and 'y' in df.columns and 'vx' in df.columns and 'vy' in df.columns:
            # Format 1: Sequential data (mock_normalized.csv)
            # Columns: frame, object_id, x, y, vx, vy, type
            self._load_sequential_format(df, filter_type)
        else:
            raise ValueError(f"Unknown data format in {file_path}")

    def _load_preprocessed_format(self, df):
        """Load data in pre-processed format with x0_x, x0_y, etc. columns."""
        print(f"📊 Loading pre-processed data format with {len(df)} samples")
        
        for idx in range(len(df)):
            # Extract input sequence (x0_x, x0_y, x0_vx, x0_vy, x1_x, x1_y, x1_vx, x1_vy, etc.)
            input_seq = []
            for i in range(self.seq_len):
                x_col = f'x{i}_x'
                y_col = f'x{i}_y'
                vx_col = f'x{i}_vx'
                vy_col = f'x{i}_vy'
                
                if x_col in df.columns and y_col in df.columns and vx_col in df.columns and vy_col in df.columns:
                    input_seq.append([
                        df.iloc[idx][x_col],
                        df.iloc[idx][y_col],
                        df.iloc[idx][vx_col],
                        df.iloc[idx][vy_col]
                    ])
                else:
                    break
            
            # Extract target sequence (y0_x, y0_y, y1_x, y1_y, etc.)
            target_seq = []
            for i in range(self.pred_len):
                x_col = f'y{i}_x'
                y_col = f'y{i}_y'
                
                if x_col in df.columns and y_col in df.columns:
                    target_seq.append([
                        df.iloc[idx][x_col],
                        df.iloc[idx][y_col]
                    ])
                else:
                    break
            
            # Only add if we have complete sequences
            if len(input_seq) == self.seq_len and len(target_seq) == self.pred_len:
                self.samples.append((np.array(input_seq), np.array(target_seq)))
        
        print(f"✅ Loaded {len(self.samples)} complete samples from pre-processed data")

    def _load_sequential_format(self, df, filter_type):
        """Load data in sequential format with frame, object_id, x, y, vx, vy, type columns."""
        print(f"📊 Loading sequential data format")
        
        # Filter by type if specified
        if 'type' in df.columns and filter_type:
            df = df[df['type'] == filter_type]
            print(f"Filtered to {len(df)} samples of type '{filter_type}'")
        
        # Group by object_id
        if 'object_id' in df.columns:
            object_ids = df['object_id'].unique()
            print(f"Found {len(object_ids)} unique objects")
        else:
            object_ids = [0]  # Treat all data as one object
            print("No object_id column found, treating all data as single object")
        
        for obj_id in object_ids:
            if 'object_id' in df.columns:
                obj_df = df[df['object_id'] == obj_id].copy()
            else:
                obj_df = df.copy()
            
            # Sort by frame if available
            if 'frame' in obj_df.columns:
                obj_df = obj_df.sort_values('frame')
            
            # Extract x, y, vx, vy data
            data = obj_df[['x', 'y', 'vx', 'vy']].values
            
            # Create sequences
            for i in range(len(data) - self.seq_len - self.pred_len + 1):
                input_seq = data[i:i+self.seq_len]
                target_seq = data[i+self.seq_len:i+self.seq_len+self.pred_len, :2]  # Only x, y
                self.samples.append((input_seq, target_seq))
        
        print(f"✅ Loaded {len(self.samples)} complete samples from sequential data")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
