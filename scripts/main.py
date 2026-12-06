"""
Main orchestrator script to run the complete pipeline
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from voltlife import config
from voltlife.data import create_dataloaders
from voltlife.models import get_model
from voltlife.trainers import train_centralized
from voltlife.trainers_fl import train_federated
from voltlife.evaluation import run_ablation_study
from voltlife.visualization import plot_ablation_study
from flwr.common import Parameters, parameters_to_ndarrays
from scripts.generate_synthetic import generate_igbt_degradation_data

def to_ndarrays(params):
    if isinstance(params, tuple) and len(params) == 2 and isinstance(params[0], Parameters):
        params = params[0]
    if isinstance(params, Parameters):
        return parameters_to_ndarrays(params)
    return list(params)

def save_federated_model(model_type, params, filename):
    if isinstance(params, Parameters):
        params = parameters_to_ndarrays(params)

    params = to_ndarrays(params)
    model = get_model(model_type)
    keys = list(model.state_dict().keys())
    assert len(keys) == len(params), f"Param mismatch: {len(keys)} vs {len(params)}"
    state_dict = {
        k: torch.tensor(v) if 'num_batches_tracked' in k else torch.tensor(v, dtype=torch.float32)
        for k, v in zip(keys, params)
    }
    model.load_state_dict(state_dict)
    torch.save({'model_state_dict': model.state_dict()}, config.MODELS_DIR / filename)

def main():
    """Run complete experiment pipeline"""
    
    print("\n" + "="*60)
    print("PHYSICS-INFORMED FEDERATED LEARNING FOR RUL PREDICTION")
    print("="*60 + "\n")
    
    # Step 1: Generate or load data
    print("Step 1: Data Preparation")
    print("-" * 60)
    
    data_path = config.DATA_DIR / "igbt_degradation.csv"
    
    if data_path.exists():
        print(f"Loading existing data from {data_path}")
        data = pd.read_csv(data_path)
    else:
        print("Generating synthetic IGBT degradation data...")
        data = generate_igbt_degradation_data(num_samples=config.NUM_SAMPLES, save_path=data_path)
    
    print(f"Data shape: {data.shape}")
    print(f"Number of samples: {data['sample_id'].nunique()}")
    print(f"Total time steps: {len(data)}\n")
    
    # Step 2: Train centralized baselines
    print("\nStep 2: Centralized Training")
    print("-" * 60)
    
    print("\n2a. Training CNN with Standard MSE Loss (Centralized)...")
    train_centralized(data, model_type='cnn', use_physics_loss=False,
                      save_path=config.MODELS_DIR / "centralized_standard_cnn.pth")
    
    print("\n2b. Training CNN with Physics-Informed Loss (Centralized)...")
    train_centralized(data, model_type='cnn', use_physics_loss=True,
                      save_path=config.MODELS_DIR / "centralized_physics_cnn.pth")

    print("\n2c. Training Transformer with Standard MSE Loss (Centralized)...")
    train_centralized(data, model_type='transformer', use_physics_loss=False,
                      save_path=config.MODELS_DIR / "centralized_standard_transformer.pth")

    print("\n2d. Training Transformer with Physics-Informed Loss (Centralized)...")
    train_centralized(data, model_type='transformer', use_physics_loss=True,
                      save_path=config.MODELS_DIR / "centralized_physics_transformer.pth")
    
    # Step 3: Train federated models
    print("\nStep 3: Federated Training")
    print("-" * 60)
    
    print("\n3a. Training CNN with Physics-Informed Loss (Federated)...")
    best_params, _ = train_federated(data, model_type='cnn', use_physics_loss=True)
    save_federated_model('cnn', best_params, "federated_physics_cnn.pth")
    
    print("\n3b. Training Transformer with Physics-Informed Loss (Federated)...")
    best_params, _ = train_federated(data, model_type='transformer', use_physics_loss=True)
    save_federated_model('transformer', best_params, "federated_physics_transformer.pth")

    print("\n3c. Training Transformer with Standard Loss (Federated)...")
    best_params, _ = train_federated(data, model_type='transformer', use_physics_loss=False)
    save_federated_model('transformer', best_params, "federated_standard_transformer.pth")

    # Step 4: Evaluation and Ablation Study
    print("\nStep 4: Evaluation and Ablation Study")
    print("-" * 60)
    
    _, _, test_loader, max_rul = create_dataloaders(data)
    results = run_ablation_study(data, test_loader, max_rul)
    
    # Step 5: Visualization
    print("\nStep 5: Visualization")
    print("-" * 60)
    
    results_df = pd.read_csv(config.RESULTS_DIR / "ablation_study_results.csv", index_col=0)
    plot_ablation_study(results_df, save_path=config.RESULTS_DIR / "ablation_study.png")
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE!")
    print("="*60)
    print(f"\nResults saved to: {config.RESULTS_DIR}")
    print(f"Models saved to: {config.MODELS_DIR}")

if __name__ == "__main__":
    main()
