"""
Centralized training baseline with Checkpoint Resuming
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from tqdm import tqdm
from voltlife import config
from voltlife.models import get_model, count_parameters
from voltlife.losses import PhysicsInformedLoss, StandardMSELoss
from voltlife.data import create_dataloaders

def train_centralized(data, model_type='cnn', use_physics_loss=True, save_path=None):
    print(f"\n{'='*60}")
    print(f"Centralized Training: {model_type.upper()} with {'Physics' if use_physics_loss else 'Standard'} Loss")
    print(f"{'='*60}\n")
    
    train_loader, val_loader, test_loader, max_rul = create_dataloaders(data)
    
    device = config.DEVICE
    model = get_model(model_type).to(device)
    print(f"Model: {model_type} | Parameters: {count_parameters(model):,} | Device: {device}\n")
    
    criterion = PhysicsInformedLoss() if use_physics_loss else StandardMSELoss()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type) if config.USE_AMP and device.type == 'cuda' else None
    
    # --- CHECKPOINT RESUMING LOGIC ---
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': []}
    
    if save_path and save_path.exists():
        print(f"🔄 Loading checkpoint from {save_path} to resume training...")
        checkpoint = torch.load(save_path, map_location=device, weights_only=False)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        start_epoch = checkpoint.get('epoch', -1) + 1
        history = checkpoint.get('history', {'train_loss': [], 'val_loss': []})
        print(f"✅ Resuming from Epoch {start_epoch} | Best Val Loss: {best_val_loss:.4f}\n")
    # ---------------------------------

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")
        for batch_idx, (X, y, physics_proxy, Tj) in enumerate(pbar):
            X, y, physics_proxy, Tj = X.to(device), y.to(device), physics_proxy.to(device), Tj.to(device)
            optimizer.zero_grad()
            
            if scaler is not None:
                with torch.amp.autocast(device_type=device.type):
                    predictions = model(X)
                    loss, _ = criterion(predictions, y, physics_proxy, Tj)
                scaler.scale(loss).backward()
                if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
            else:
                predictions = model(X)
                loss, _ = criterion(predictions, y, physics_proxy, Tj)
                loss.backward()
                if (batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                    optimizer.step(); optimizer.zero_grad()
            
            train_loss += loss.item()
            train_batches += 1
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_train_loss = train_loss / train_batches
        history['train_loss'].append(avg_train_loss)
        
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for X, y, physics_proxy, Tj in val_loader:
                X, y, physics_proxy, Tj = X.to(device), y.to(device), physics_proxy.to(device), Tj.to(device)
                predictions = model(X)
                loss, _ = criterion(predictions, y, physics_proxy, Tj)
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        history['val_loss'].append(avg_val_loss)
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            if save_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'max_rul': max_rul,
                    'history': history
                }, save_path)
                print(f"  ✓ Saved best model (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    return model, history, max_rul
