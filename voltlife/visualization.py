"""
Visualization scripts for results and analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from voltlife import config

def plot_training_history(history, title, save_path=None):
    """Plot training and validation loss"""
    
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss', linewidth=2)
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()

def plot_predictions_vs_ground_truth(predictions, ground_truth, title, save_path=None):
    """Plot predictions vs ground truth"""
    
    plt.figure(figsize=(12, 6))
    
    sorted_indices = np.argsort(ground_truth)
    predictions_sorted = predictions[sorted_indices]
    ground_truth_sorted = ground_truth[sorted_indices]
    
    plt.scatter(ground_truth_sorted, predictions_sorted, alpha=0.6, s=20)
    plt.plot([ground_truth.min(), ground_truth.max()], 
             [ground_truth.min(), ground_truth.max()], 
             'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Ground Truth RUL (cycles)', fontsize=12)
    plt.ylabel('Predicted RUL (cycles)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()

def plot_ablation_study(results_df, save_path=None):
    """Plot ablation study results"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].bar(results_df.index, results_df['RMSE'], color='steelblue')
    axes[0, 0].set_ylabel('RMSE (cycles)', fontsize=11)
    axes[0, 0].set_title('Root Mean Squared Error', fontsize=12)
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    axes[0, 1].bar(results_df.index, results_df['MAE'], color='coral')
    axes[0, 1].set_ylabel('MAE (cycles)', fontsize=11)
    axes[0, 1].set_title('Mean Absolute Error', fontsize=12)
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    axes[1, 0].bar(results_df.index, results_df['R2'], color='mediumseagreen')
    axes[1, 0].set_ylabel('R² Score', fontsize=11)
    axes[1, 0].set_title('R² Score (higher is better)', fontsize=12)
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    axes[1, 1].bar(results_df.index, results_df['Accuracy_10%'] * 100, color='mediumpurple')
    axes[1, 1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[1, 1].set_title('Predictions within 10% of Ground Truth', fontsize=12)
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Ablation Study Results', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()

def plot_degradation_trajectory(data, sample_id, predictions=None, save_path=None):
    """Plot degradation trajectory for a specific sample"""
    
    sample_data = data[data['sample_id'] == sample_id].sort_values('time_step')
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(sample_data['time_step'], sample_data['Vce_on'], 'b-', linewidth=2, label='Vce(on)')
    plt.axhline(y=sample_data['EOL_threshold'].iloc[0], color='r', linestyle='--', 
                linewidth=2, label=f'EOL Threshold ({config.EOL_THRESHOLD*100}% increase)')
    plt.xlabel('Time Step', fontsize=11)
    plt.ylabel('Vce(on) (V)', fontsize=11)
    plt.title(f'IGBT Degradation Trajectory (Sample {sample_id})', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.plot(sample_data['time_step'], sample_data['RUL'], 'g-', linewidth=2, label='Ground Truth RUL')
    
    if predictions is not None:
        plt.plot(sample_data['time_step'].values[:len(predictions)], 
                 predictions[:len(sample_data)], 
                 'r--', linewidth=2, label='Predicted RUL')
    
    plt.xlabel('Time Step', fontsize=11)
    plt.ylabel('Remaining Useful Life (cycles)', fontsize=11)
    plt.title('Remaining Useful Life', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()
