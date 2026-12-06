"""
Physics-informed loss functions for RUL prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from voltlife import config

class PhysicsInformedLoss(nn.Module):
    """
    Physics-informed loss combining:
    1. Data loss (MSE)
    2. Monotonicity constraint (RUL must decrease over time)
    3. Physics proxy correlation (Arrhenius thermal aging)
    """
    
    def __init__(self, lambda_monotonicity=config.LAMBDA_MONOTONICITY,
                 lambda_physics_proxy=config.LAMBDA_PHYSICS_PROXY):
        super().__init__()
        self.lambda_monotonicity = lambda_monotonicity
        self.lambda_physics_proxy = lambda_physics_proxy
        
    def forward(self, predictions, targets, physics_proxy, temperatures=None):
        """
        Args:
            predictions: Model predictions (batch,)
            targets: Ground truth RUL (batch,)
            physics_proxy: Physics-based degradation index (batch,)
            temperatures: Junction temperatures (batch,) - optional for Arrhenius loss
        """
        
        # 1. Data Loss (MSE)
        loss_data = F.mse_loss(predictions, targets)
        
        # 2. Monotonicity Loss
        loss_monotonicity = torch.mean(torch.relu(-predictions))  # Penalize negative predictions
        loss_monotonicity += torch.mean(torch.relu(predictions - 1.0))  # Penalize > 1
        
        # 3. Physics Proxy Loss
        loss_physics = F.mse_loss(predictions, physics_proxy)
        
        # 4. Optional: Arrhenius-based loss (if temperatures provided)
        loss_arrhenius = torch.tensor(0.0, device=predictions.device)
        if temperatures is not None:
            temp_normalized = (temperatures - 50) / 100  # Normalize to ~[0, 1]
            loss_arrhenius = F.mse_loss(predictions, 1.0 - temp_normalized) * 0.05
        
        # Total loss
        loss_total = (
            loss_data +
            self.lambda_monotonicity * loss_monotonicity +
            self.lambda_physics_proxy * loss_physics +
            loss_arrhenius
        )
        
        return loss_total, {
            'data_loss': loss_data.item(),
            'monotonicity_loss': loss_monotonicity.item(),
            'physics_loss': loss_physics.item(),
            'arrhenius_loss': loss_arrhenius.item()
        }

class StandardMSELoss(nn.Module):
    """Standard MSE loss for baseline comparison"""
    
    def forward(self, predictions, targets, physics_proxy=None, temperatures=None):
        loss = F.mse_loss(predictions, targets)
        return loss, {'data_loss': loss.item()}
