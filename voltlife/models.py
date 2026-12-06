"""
Neural network architectures for RUL prediction
Optimized for RTX 3050 (6GB VRAM)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from voltlife import config

class Baseline1DCNN(nn.Module):
    """
    Lightweight 1D-CNN for time-series RUL prediction
    """
    
    def __init__(self, input_dim=config.CNN_CONFIG['input_dim'], 
                 channels=config.CNN_CONFIG['channels'],
                 kernel_size=config.CNN_CONFIG['kernel_size'],
                 dropout=config.CNN_CONFIG['dropout']):
        super().__init__()
        
        self.conv_layers = nn.ModuleList()
        in_channels = input_dim
        
        for out_channels in channels:
            self.conv_layers.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            )
            in_channels = out_channels
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels[-1], 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        x = x.transpose(1, 2)  # -> (batch, features, seq_len)
        
        for conv in self.conv_layers:
            x = conv(x)
        
        x = self.pool(x).squeeze(-1)  # -> (batch, channels[-1])
        x = self.fc(x)  # -> (batch, 1)
        
        return x.squeeze(-1)

class TinyTransformer(nn.Module):
    """
    Lightweight Transformer for time-series RUL prediction
    """
    
    def __init__(self, input_dim=config.TRANSFORMER_CONFIG['input_dim'],
                 seq_len=config.TRANSFORMER_CONFIG['seq_len'],
                 d_model=config.TRANSFORMER_CONFIG['d_model'],
                 nhead=config.TRANSFORMER_CONFIG['nhead'],
                 num_layers=config.TRANSFORMER_CONFIG['num_layers'],
                 dim_feedforward=config.TRANSFORMER_CONFIG['dim_feedforward'],
                 dropout=config.TRANSFORMER_CONFIG['dropout']):
        super().__init__()
        
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, seq_len, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        x = self.embedding(x) + self.pos_encoder
        x = self.transformer(x)
        
        # Take the last timestep's output
        x = x[:, -1, :]  # -> (batch, d_model)
        x = self.fc(x)  # -> (batch, 1)
        
        return x.squeeze(-1)

def get_model(model_type='cnn'):
    """Factory function to get model by type"""
    if model_type == 'cnn':
        return Baseline1DCNN()
    elif model_type == 'transformer':
        return TinyTransformer()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
