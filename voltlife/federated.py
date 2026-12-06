"""
Federated Learning Client for Flower
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import flwr as fl
import numpy as np
from voltlife import config as proj_config
from voltlife.models import get_model
from voltlife.losses import PhysicsInformedLoss, StandardMSELoss
from voltlife.data import IGBTRULDataset

class IGBTClient(fl.client.NumPyClient):
    """Flower client for IGBT RUL prediction"""
    
    def __init__(self, client_data, model_type='cnn', use_physics_loss=True):
        self.client_data = client_data
        self.model_type = model_type
        self.use_physics_loss = use_physics_loss
        
        # Create dataset and dataloader
        self.dataset = IGBTRULDataset(client_data, is_train=True)
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=proj_config.BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )
        
        # Initialize model
        self.device = proj_config.DEVICE
        self.model = get_model(model_type).to(self.device)
        
        # Loss function
        self.criterion = PhysicsInformedLoss() if use_physics_loss else StandardMSELoss()
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=proj_config.LEARNING_RATE,
            weight_decay=proj_config.WEIGHT_DECAY
        )
        
        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler(self.device.type) if proj_config.USE_AMP and self.device.type == 'cuda' else None
        
    def get_parameters(self, config):
        """Get model parameters as numpy arrays"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Set model parameters from numpy arrays"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
    
    def fit(self, parameters, config):
        """Train model on local data"""
        self.set_parameters(parameters)
        
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(proj_config.LOCAL_EPOCHS):
            for batch_idx, (X, y, physics_proxy, Tj) in enumerate(self.dataloader):
                X, y, physics_proxy, Tj = X.to(self.device), y.to(self.device), \
                                          physics_proxy.to(self.device), Tj.to(self.device)
                
                self.optimizer.zero_grad()
                
                if self.scaler is not None:
                    with torch.amp.autocast(device_type=self.device.type):
                        predictions = self.model(X)
                        loss, loss_dict = self.criterion(predictions, y, physics_proxy, Tj)
                    
                    self.scaler.scale(loss).backward()
                    
                    if (batch_idx + 1) % proj_config.GRADIENT_ACCUMULATION_STEPS == 0:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                else:
                    predictions = self.model(X)
                    loss, loss_dict = self.criterion(predictions, y, physics_proxy, Tj)
                    loss.backward()
                    
                    if (batch_idx + 1) % proj_config.GRADIENT_ACCUMULATION_STEPS == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"Client trained. Avg loss: {avg_loss:.4f}")
        
        return self.get_parameters(config={}), len(self.dataset), {'loss': float(avg_loss)}
    
    def evaluate(self, parameters, config):
        """Evaluate model on local data"""
        self.set_parameters(parameters)
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for X, y, physics_proxy, Tj in self.dataloader:
                X, y, physics_proxy, Tj = X.to(self.device), y.to(self.device), \
                                          physics_proxy.to(self.device), Tj.to(self.device)
                
                predictions = self.model(X)
                loss, _ = self.criterion(predictions, y, physics_proxy, Tj)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        return float(avg_loss), len(self.dataset), {'loss': float(avg_loss)}
