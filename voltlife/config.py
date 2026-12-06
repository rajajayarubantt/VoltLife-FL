"""
Configuration file for Physics-Informed Federated Learning RUL Prediction
Optimized for RTX 3050 (6GB VRAM)
"""

import torch
from pathlib import Path

# ============= PATHS =============
PROJECT_ROOT = Path(__file__).parent.parent  # voltlife/ -> project root
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

# Create directories
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# ============= HARDWARE =============
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# VRAM Optimization for RTX 3050 (6GB)
BATCH_SIZE = 65
GRADIENT_ACCUMULATION_STEPS = 2  # Effective batch size = 128
USE_AMP = True  # Automatic Mixed Precision

# ============= DATA =============
# Synthetic IGBT data parameters
NUM_SAMPLES = 1000  # Total degradation trajectories
SEQ_LENGTH = 30     # Sliding window size
STRIDE = 1          # Window stride
NUM_FEATURES = 4    # Vce, Ic, Tc, Tj

# Federated Learning - Non-IID split
NUM_CLIENTS = 3
DIRICHLET_ALPHA = 100.0  # Lower = more non-IID

# Train/Val/Test split
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ============= MODEL ARCHITECTURES =============
# 1D-CNN Architecture
CNN_CONFIG = {
    'input_dim': NUM_FEATURES,
    'channels': [32, 64],
    'kernel_size': 3,
    'dropout': 0.2
}

# Tiny Transformer Architecture
TRANSFORMER_CONFIG = {
    'input_dim': NUM_FEATURES,
    'seq_len': SEQ_LENGTH,
    'd_model': 64,
    'nhead': 4,
    'num_layers': 2,
    'dim_feedforward': 128,
    'dropout': 0.1
}

# ============= TRAINING =============
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

# ============= PHYSICS LOSS =============
LAMBDA_MONOTONICITY = 0.1
LAMBDA_PHYSICS_PROXY = 0.1

# ============= FEDERATED LEARNING =============
NUM_ROUNDS = 50
CLIENT_FRACTION = 1.0  # Use all clients each round
LOCAL_EPOCHS = 2

# ============= EVALUATION =============
EOL_THRESHOLD = 0.2  # 20% increase in Vce(on) = End of Life
