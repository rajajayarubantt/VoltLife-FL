"""
PyTorch Dataset classes for RUL prediction with sliding windows
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from voltlife import config

class IGBTRULDataset(Dataset):
    """
    Dataset for IGBT RUL prediction using sliding windows
    """
    
    def __init__(self, data, seq_length=config.SEQ_LENGTH, stride=config.STRIDE, is_train=True):
        """
        Args:
            data: DataFrame with IGBT degradation data
            seq_length: Length of sliding window
            stride: Stride for sliding window
            is_train: Whether this is training data (applies normalization)
        """
        self.seq_length = seq_length
        self.stride = stride
        
        # Features and target
        self.feature_cols = ['Vce_on', 'Ic', 'Tc', 'Tj']
        self.target_col = 'RUL'
        self.physics_proxy_col = 'physics_proxy'
        
        # Store raw data
        self.data = data.copy()
        
        # Normalize features
        if is_train:
            self.scaler = MinMaxScaler()
            self.data[self.feature_cols] = self.scaler.fit_transform(self.data[self.feature_cols])
        else:
            # For val/test, we'll use the scaler from training (passed externally)
            pass
        
        # Normalize RUL to [0, 1]
        max_rul = self.data['RUL'].max()
        self.data['RUL_normalized'] = self.data['RUL'] / max_rul
        self.max_rul = max_rul
        
        # Create sliding windows
        self.windows = self._create_windows()
        
    def _create_windows(self):
        """Create sliding windows from time series data"""
        windows = []
        
        # Group by sample_id
        for sample_id, group in self.data.groupby('sample_id'):
            group = group.sort_values('time_step').reset_index(drop=True)
            
            # Create sliding windows
            for i in range(0, len(group) - self.seq_length + 1, self.stride):
                window = group.iloc[i:i + self.seq_length]
                windows.append(window)
        
        return windows
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = self.windows[idx]
        
        # Features: (seq_length, num_features)
        X = window[self.feature_cols].values.astype(np.float32)
        
        # Target: RUL (scalar)
        y = window['RUL_normalized'].iloc[-1].astype(np.float32)
        
        # Physics proxy for loss calculation
        physics_proxy = window[self.physics_proxy_col].iloc[-1].astype(np.float32)
        
        # Temperature for physics loss (Tj)
        Tj = window['Tj'].iloc[-1].astype(np.float32)
        
        return torch.tensor(X), torch.tensor(y), torch.tensor(physics_proxy), torch.tensor(Tj)

class FederatedDataSplitter:
    """
    Split data into non-IID partitions for federated learning using Dirichlet distribution
    """
    
    def __init__(self, data, num_clients=config.NUM_CLIENTS, alpha=config.DIRICHLET_ALPHA):
        self.data = data
        self.num_clients = num_clients
        self.alpha = alpha
        
    def split(self):
        """Split data into physically non-IID client partitions based on operating regimes."""
        print(f"Splitting data into {self.num_clients} non-IID clients (Regime-Based)...")
        
        # 1. Calculate average operating conditions for each device (sample_id)
        sample_stats = self.data.groupby('sample_id').agg({'Tc': 'mean', 'Ic': 'mean'}).reset_index()
        
        # 2. Sort devices by average Case Temperature (Tc) to create distinct thermal regimes
        sample_stats = sample_stats.sort_values('Tc')
        sorted_ids = sample_stats['sample_id'].tolist()
        
        # 3. Distribute devices round-robin to ensure balanced but non-IID splits
        client_sample_ids = [[] for _ in range(self.num_clients)]
        for i, sid in enumerate(sorted_ids):
            client_sample_ids[i % self.num_clients].append(sid)
        
        # 4. Create client dataframes
        client_data = []
        for client_id in range(self.num_clients):
            sids = client_sample_ids[client_id]
            client_df = self.data[self.data['sample_id'].isin(sids)].copy()
            client_data.append(client_df)
            
            avg_tc = client_df['Tc'].mean()
            print(f"  Client {client_id}: {len(sids)} samples, Avg Tc: {avg_tc:.2f}°C, {len(client_df)} time steps")
        
        return client_data

def create_dataloaders(data, test_scaler=None):
    """Create train, validation, and test dataloaders"""
    
    # Split by sample_id to avoid data leakage
    sample_ids = data['sample_id'].unique()
    np.random.shuffle(sample_ids)
    
    n_train = int(len(sample_ids) * config.TRAIN_RATIO)
    n_val = int(len(sample_ids) * config.VAL_RATIO)
    
    train_ids = sample_ids[:n_train]
    val_ids = sample_ids[n_train:n_train + n_val]
    test_ids = sample_ids[n_train + n_val:]
    
    train_data = data[data['sample_id'].isin(train_ids)]
    val_data = data[data['sample_id'].isin(val_ids)]
    test_data = data[data['sample_id'].isin(test_ids)]
    
    # Create datasets
    train_dataset = IGBTRULDataset(train_data, is_train=True)
    
    # For val/test, use the same scaler as training
    val_dataset = IGBTRULDataset(val_data, is_train=False)
    val_dataset.scaler = train_dataset.scaler
    val_dataset.data[val_dataset.feature_cols] = val_dataset.scaler.transform(val_dataset.data[val_dataset.feature_cols])
    val_dataset.data['RUL_normalized'] = val_dataset.data['RUL'] / train_dataset.max_rul
    val_dataset.windows = val_dataset._create_windows()
    
    test_dataset = IGBTRULDataset(test_data, is_train=False)
    test_dataset.scaler = train_dataset.scaler
    test_dataset.data[test_dataset.feature_cols] = test_dataset.scaler.transform(test_dataset.data[test_dataset.feature_cols])
    test_dataset.data['RUL_normalized'] = test_dataset.data['RUL'] / train_dataset.max_rul
    test_dataset.windows = test_dataset._create_windows()
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # Windows doesn't support multiprocessing well
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.max_rul
