"""
Evaluation metrics for RUL prediction
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from voltlife import config
from voltlife.models import get_model
from voltlife.data import IGBTRULDataset

def evaluate_model(model, dataloader, max_rul, device=config.DEVICE):
    """
    Evaluate model on test set
    
    Returns:
        metrics: Dictionary with evaluation metrics
        predictions: Array of predictions
        ground_truth: Array of ground truth values
    """
    
    model.eval()
    all_predictions = []
    all_ground_truth = []
    
    with torch.no_grad():
        for X, y, physics_proxy, Tj in dataloader:
            X = X.to(device)
            predictions = model(X)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_ground_truth.extend(y.numpy())
    
    predictions = np.array(all_predictions)
    ground_truth = np.array(all_ground_truth)
    
    # Denormalize
    predictions_denorm = predictions * max_rul
    ground_truth_denorm = ground_truth * max_rul
    
    # Calculate metrics
    metrics = {
        'RMSE': np.sqrt(mean_squared_error(ground_truth_denorm, predictions_denorm)),
        'MAE': mean_absolute_error(ground_truth_denorm, predictions_denorm),
        'R2': r2_score(ground_truth_denorm, predictions_denorm),
        'SMAPE': np.mean(2.0 * np.abs(ground_truth_denorm - predictions_denorm) / (np.abs(ground_truth_denorm) + np.abs(predictions_denorm) + 1e-8)) * 100
    }
    
    accuracy_within_10_percent = np.mean(np.abs(ground_truth_denorm - predictions_denorm) / (ground_truth_denorm + 1e-8) < 0.1)
    metrics['Accuracy_10%'] = accuracy_within_10_percent
    
    errors = predictions_denorm - ground_truth_denorm
    score = np.sum(np.where(errors < 0, 
                            np.exp(-errors / 13) - 1, 
                            np.exp(errors / 10) - 1))
    metrics['Score'] = score
    
    return metrics, predictions_denorm, ground_truth_denorm

def run_ablation_study(data, test_loader, max_rul):
    """
    Run ablation study comparing different configurations
    """
    
    print("\n" + "="*60)
    print("ABLATION STUDY")
    print("="*60 + "\n")
    
    results = {}
    
    # Configuration 1: CNN + Standard Loss + Centralized
    print("1. CNN + Standard Loss + Centralized")
    model = get_model('cnn').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "centralized_standard_cnn.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['CNN_Standard_Centralized'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.2f}, MAE: {metrics['MAE']:.2f}\n")
    
    # Configuration 2: CNN + Physics Loss + Centralized
    print("2. CNN + Physics Loss + Centralized")
    model = get_model('cnn').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "centralized_physics_cnn.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['CNN_Physics_Centralized'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.2f}, MAE: {metrics['MAE']:.2f}\n")
    
    # Configuration 3: CNN + Physics Loss + Federated
    print("3. CNN + Physics Loss + Federated")
    model = get_model('cnn').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "federated_physics_cnn.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['CNN_Physics_Federated'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.2f}, MAE: {metrics['MAE']:.2f}\n")
    
    # Configuration 4: Transformer + Physics Loss + Federated
    print("4. Transformer + Physics Loss + Federated")
    model = get_model('transformer').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "federated_physics_transformer.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['Transformer_Physics_Federated'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.2f}, MAE: {metrics['MAE']:.2f}\n")

    # Configuration 5: Transformer + Standard Loss + Centralized
    print("5. Transformer + Standard Loss + Centralized")
    model = get_model('transformer').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "centralized_standard_transformer.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['Transformer_Standard_Centralized'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.4f}, MAE: {metrics['MAE']:.4f}\n")

    # Configuration 6: Transformer + Physics Loss + Centralized
    print("6. Transformer + Physics Loss + Centralized")
    model = get_model('transformer').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "centralized_physics_transformer.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['Transformer_Physics_Centralized'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.4f}, MAE: {metrics['MAE']:.4f}\n")

    # Configuration 7: Transformer + Standard Loss + Federated
    print("7. Transformer + Standard Loss + Federated")
    model = get_model('transformer').to(config.DEVICE)
    checkpoint = torch.load(config.MODELS_DIR / "federated_standard_transformer.pth", map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics, _, _ = evaluate_model(model, test_loader, max_rul)
    results['Transformer_Standard_Federated'] = metrics
    print(f"   RMSE: {metrics['RMSE']:.4f}, MAE: {metrics['MAE']:.4f}\n")
    
    # Save results
    results_df = pd.DataFrame(results).T
    results_df.to_csv(config.RESULTS_DIR / "ablation_study_results.csv")
    
    print("\n" + "="*60)
    print("ABLATION STUDY RESULTS")
    print("="*60)
    print(results_df)
    
    return results
