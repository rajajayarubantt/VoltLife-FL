---
license: mit
library_name: pytorch
tags:
- physics-informed
- federated-learning
- time-series
- prognostics
- igbt
- remaining-useful-life
- power-electronics
- nasa-dataset
metrics:
- rmse
- mae
- r2
- smape
---

# ⚡ VoltLife-FL: Physics-Informed Federated IGBT RUL Predictor

**VoltLife-FL** is a lightweight, physics-informed time-series model designed to predict the Remaining Useful Life (RUL) of power semiconductor devices (specifically IGBTs and SiC MOSFETs). 

This model represents the best-performing configuration from the VoltLife-FL research project: a **Tiny Time-Series Transformer** trained using **Federated Learning** with an **Arrhenius-based Physics-Informed Loss**.

## 🌟 Key Features
- **Privacy-Preserving:** Trained via Federated Learning (FedAvg), simulating distributed OEM fleets without sharing raw telemetry data.
- **Physics-Grounded:** The loss function embeds the Arrhenius thermal aging law, which acts as a universal regularizer.
- **Client Drift Mitigation:** Research shows that while standard Federated Learning suffers from severe performance drops on non-IID data, adding the Physics Loss completely eliminates this degradation for the Transformer architecture.
- **Edge-Ready:** The Tiny Transformer architecture is highly optimized for resource-constrained edge deployment (e.g., Infineon AURIX™ / PSoC™ Edge).

## 📊 Model Performance

Evaluated on the NASA IGBT Accelerated Aging Dataset using a regime-based non-IID federated split.

| Metric | Value |
| :--- | :--- |
| **R² Score** | 0.549 |
| **RMSE** | 0.193 |
| **MAE** | 0.141 |
| **SMAPE** | 39.37% |
| **Accuracy @ 10%** | 31.7% |

*(Note: While the R² is 0.549, this model maintains 100% of its centralized performance in a federated setting, whereas a standard Transformer drops by ~53% under the same conditions.)*

## 📥 How to Use

### 1. Download the Model
```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(repo_id="rubandev/voltlife-fl-model", filename="model.pth")
config_path = hf_hub_download(repo_id="rubandev/voltlife-fl-model", filename="config.py")
models_path = hf_hub_download(repo_id="rubandev/voltlife-fl-model", filename="models.py")
```

### 2. Load and Run Inference
```python
import torch
import sys, os
sys.path.append(os.path.dirname(models_path))
sys.path.append(os.path.dirname(config_path))

import config
from models import get_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = get_model('transformer').to(device)

checkpoint = torch.load(model_path, map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Dummy input: (Batch=1, Sequence_Length=30, Features=4)
# Features: [Vce_on, Ic, Tc, Tj]
dummy_input = torch.randn(1, 30, 4).to(device)

with torch.no_grad():
    prediction = model(dummy_input)
    print(f"Predicted Normalized RUL: {prediction.item():.4f}")
```

## 📚 Dataset & Training Details

- **Dataset:** NASA IGBT Accelerated Aging Dataset (Sonnenfeld, Goebel, Celaya, 2008).
- **Architecture:** Tiny Time-Series Transformer (d_model=64, nhead=4, num_layers=2).
- **Physics Loss:** Combines MSE with Monotonicity constraints and an Arrhenius cumulative damage proxy.
- **Federated Setup:** 3 simulated clients split by thermal operating regimes (Non-IID).

## ⚠️ Limitations

1. **Failure Mode Specificity:** The model is trained on thermal overstress and latch-up failure modes. It may not generalize to electrical overstress (EOS) or time-dependent dielectric breakdown (TDDB) without retraining.
2. **Transient Features:** The current model relies on steady-state features ($V_{ce(on)}$, $I_c$, $T_c$). As noted in the foundational NASA paper, incorporating the **transient turn-off voltage peak** could significantly improve prognostic accuracy for thermal impedance degradation.
3. **Data Scale:** Trained on accelerated lab data. Real-world fleet deployment may require domain adaptation or fine-tuning.
