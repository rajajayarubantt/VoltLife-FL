<div align="center">

# VoltLife-FL

### Physics-Informed Federated Learning for Power Electronics Prognostics

Privacy-preserving Remaining Useful Life (RUL) prediction for IGBTs and SiC MOSFETs, with Arrhenius thermal-aging physics embedded directly in the training objective.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flower](https://img.shields.io/badge/Federated-Flower-6f42c1.svg)](https://flower.ai/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Hugging%20Face-yellow)](https://huggingface.co/rubandev/voltlife-fl-model)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Gradio%20Space-orange)](https://huggingface.co/spaces/rubandev/VoltLife-FL-Demo)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24946454.svg)](https://doi.org/10.5281/zenodo.24946454)

[**Demo**](https://huggingface.co/spaces/rubandev/VoltLife-FL-Demo) ·
[**Pre-trained Model**](https://huggingface.co/rubandev/voltlife-fl-model) ·
[**Quick Start**](#quick-start) ·
[**Results**](#results) ·
[**Report an Issue**](https://github.com/rajajayarubantt/VoltLife-FL/issues)

</div>

---

## Overview

**VoltLife-FL** is an open-source framework for predicting the Remaining Useful Life (RUL) of power semiconductor devices. It combines **Physics-Informed Neural Networks (PINNs)** with **Federated Learning (FL)** so that organizations, such as automotive OEMs, can collaboratively train degradation models **without sharing proprietary fleet telemetry**.

The central finding: standard federated training suffers from severe *client drift* on heterogeneous (non-IID) fleets, and adding a physics-based loss removes it.

### Highlights

| | |
| :--- | :--- |
| **Privacy-preserving** | Federated training with [Flower](https://flower.ai/) across non-IID data silos. Only model weights leave each client. |
| **Physics-informed** | Arrhenius thermal-aging law and monotonic-degradation constraints are built into the loss function. |
| **Drift-resistant** | The standard Transformer loses ~53% of its R² under federation; the physics-informed Transformer does not (R² 0.548 → 0.549). |
| **Edge-ready** | A Tiny Time-Series Transformer and a 1D-CNN, sized for resource-constrained targets such as Infineon AURIX™ / PSoC™ Edge. |
| **Reproducible** | One command runs the full 7-configuration ablation and generates all plots. |

---

## Table of Contents

- [Architecture](#architecture)
- [Results](#results)
- [Quick Start](#quick-start)
- [Method](#method)
- [Project Structure](#project-structure)
- [Resources](#resources)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

---

## Architecture

<div align="center">
  <img src="assets/architecture.png" alt="VoltLife-FL architecture: federated clients with local physics-informed Transformers, FedAvg aggregation server, and the physics-informed objective" width="100%">
  <p><em><b>Figure 1.</b> VoltLife-FL system overview. Each OEM client trains a local physics-informed model on private telemetry; the server aggregates parameters with FedAvg and never sees raw data.</em></p>
</div>

The pipeline has three stages:

1. **Data pipeline.** NASA PCoE IGBT aging files are parsed, cleaned and converted into sliding windows of `(Vce_on, Ic, Tc, Tj)`, along with an Arrhenius cumulative-damage proxy.
2. **Local training.** Each client trains a 1D-CNN or Tiny Transformer with either the standard MSE loss or the physics-informed loss.
3. **Federated aggregation.** A Flower server combines client weights with FedAvg over repeated communication rounds and evaluates the global model.

---

## Results

VoltLife-FL is evaluated on the [NASA IGBT Accelerated Aging dataset](https://data.nasa.gov/dataset/insulated-gate-bipolar-transistor-igbt-accelerated-aging) using a regime-based non-IID split (3 clients, sorted by average operating temperature).

### Ablation study

| Configuration | RMSE ↓ | MAE ↓ | R² ↑ | SMAPE ↓ | Acc@10% ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN + Standard + Centralized | 0.281 | 0.229 | 0.042 | 51.94 | 8.9% |
| **CNN + Physics + Centralized** | **0.170** | **0.122** | **0.648** | **35.78** | **35.8%** |
| CNN + Physics + Federated | 0.223 | 0.184 | 0.398 | 46.84 | 12.2% |
| Transformer + Standard + Centralized | 0.184 | 0.123 | 0.587 | 33.38 | 31.3% |
| Transformer + Standard + Federated | 0.245 | 0.179 | 0.274 | 44.61 | 26.6% |
| Transformer + Physics + Centralized | 0.193 | 0.151 | 0.548 | 40.83 | 14.9% |
| **Transformer + Physics + Federated** | **0.193** | **0.141** | **0.549** | **39.37** | **31.7%** |

> **Key finding.** Under federation, the standard Transformer drops from R² **0.587 → 0.274** (client drift). The physics-informed Transformer holds at R² **0.548 → 0.549**, so its federated performance matches its centralized performance. In this setting the physics loss acts as a regularizing anchor that limits local overfitting on heterogeneous clients.
>
> **Note.** Physics regularization trades a small amount of centralized Transformer accuracy (R² 0.587 vs 0.548) for federated stability. The CNN also shows a centralized-to-federated gap (R² 0.648 → 0.398), so the drift-free result applies to the Transformer.

### Metric comparison

<table align="center">
  <tr>
    <td align="center"><img src="assets/result/R2.png" alt="R² across the ablation configurations" width="100%"><br><sub><b>R²</b> (higher is better)</sub></td>
    <td align="center"><img src="assets/result/RMSE.png" alt="RMSE across the ablation configurations" width="100%"><br><sub><b>RMSE</b> (lower is better)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/result/MAE.png" alt="MAE across the ablation configurations" width="100%"><br><sub><b>MAE</b> (lower is better)</sub></td>
    <td align="center"><img src="assets/result/Prediction.png" alt="Predictions within 10% of ground truth" width="100%"><br><sub><b>Prediction accuracy</b>: predictions within 10% of ground truth</sub></td>
  </tr>
</table>

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/rajajayarubantt/VoltLife-FL.git
cd VoltLife-FL
pip install -r requirements.txt
```

Requires Python 3.8+ and PyTorch 2.1+.

### 2. Data preparation

1. Download the dataset from the [NASA Data Portal](https://data.nasa.gov/dataset/insulated-gate-bipolar-transistor-igbt-accelerated-aging).
2. Extract the `.mat` files into a folder named `IGBTAgingData_04022009`.
3. Run the preparation script:

```bash
python -m scripts.prepare_nasa_data --root "IGBTAgingData_04022009" --out data
```

The parser handles known NASA data quirks automatically, including the 600 mA collector-current drift and the misspelled `packageTempurature` fields.

No dataset on hand? Generate synthetic data for a quick smoke test:

```bash
python -m scripts.generate_synthetic
```

### 3. Training and evaluation

Run the full 7-configuration ablation pipeline:

```bash
python -m scripts.main
```

This runs the centralized baselines and the Flower federated simulations, then writes metrics and ablation plots to `results/`.

### 4. Try the demo

An interactive Gradio demo is hosted on [Hugging Face Spaces](https://huggingface.co/spaces/rubandev/VoltLife-FL-Demo). To run it locally:

```bash
python app/app.py
```

---

## Method

### Physics-informed loss

Instead of a purely data-driven MSE, training minimizes

$$
\mathcal{L}_{total} = \mathcal{L}_{MSE} + \lambda_1\,\mathcal{L}_{monotonicity} + \lambda_2\,\mathcal{L}_{Arrhenius}
$$

| Term | Purpose |
| :--- | :--- |
| $\mathcal{L}_{MSE}$ | Data fidelity between predicted and true RUL. |
| $\mathcal{L}_{monotonicity}$ | Penalizes predicted RUL that increases over time, since wear-out is irreversible. |
| $\mathcal{L}_{Arrhenius}$ | Encourages predictions to correlate with cumulative thermal damage. |

The Arrhenius damage proxy is

$$
\Phi(t) = \int \exp\!\left(-\frac{E_a}{k_B\,T_j}\right)\mathrm{d}t, \qquad E_a = 0.7\ \text{eV}
$$

The **Standard** baseline sets $\lambda_1 = \lambda_2 = 0$.

### Models

| Model | Description |
| :--- | :--- |
| **Baseline 1D-CNN** | Two Conv1d blocks (4→32→64, BatchNorm, ReLU, Dropout), global average pooling, and a small MLP head (~18K parameters). |
| **Tiny Time-Series Transformer** | Linear embedding with positional encoding, a stack of self-attention encoder layers, temporal pooling, and a regression head. |

Both take a window of shape `(batch, 30, 4)` over `Vce_on`, `Ic`, `Tc` and `Tj`, and predict normalized RUL in `[0, 1]`.

### Federated setup

Three simulated OEM clients are created with a regime-based non-IID split, sorting devices by average operating temperature into low, mid and high regimes. A Flower server aggregates client weights with `FedAvg` and never sees raw telemetry.

---

## Project Structure

```text
VoltLife-FL/
├── voltlife/                  # Core ML package
│   ├── config.py              # Hyperparameters and physics constants
│   ├── models.py              # 1D-CNN and Tiny Transformer
│   ├── losses.py              # Standard and physics-informed losses
│   ├── data.py                # Datasets and non-IID splitters
│   ├── federated.py           # Flower client and server logic
│   ├── trainers.py            # Training loops
│   ├── evaluation.py          # RMSE, MAE, R², SMAPE, Acc@10%
│   └── visualization.py       # Plotting utilities
│
├── scripts/                   # Entry points
│   ├── main.py                # Runs the full ablation pipeline
│   ├── prepare_nasa_data.py   # NASA dataset parser
│   └── generate_synthetic.py  # Synthetic data generator
│
├── app/
│   └── app.py                 # Gradio demo (Hugging Face Space)
│
├── assets/                    # README figures
├── data/                      # Processed CSVs (gitignored)
├── models/                    # Checkpoints (gitignored)
└── results/                   # Plots and metrics (gitignored)
```

---

## Resources

| Resource | Link |
| :--- | :--- |
| Pre-trained model | [Hugging Face Hub](https://huggingface.co/rubandev/voltlife-fl-model) |
| Interactive demo | [Gradio Space](https://huggingface.co/spaces/rubandev/VoltLife-FL-Demo) |
| Dataset | [NASA IGBT Accelerated Aging (PCoE)](https://data.nasa.gov/dataset/insulated-gate-bipolar-transistor-igbt-accelerated-aging) |
| Model card | [`model_card.md`](model_card.md) |
| Paper | [DOI](https://doi.org/10.5281/zenodo.24946454) |


---

## 📝 Citation

If you use VoltLife-FL in your research, please cite:

```bibtex
@misc{rajajayaruban2026remcl,
  title={VoltLife-FL: Physics-Informed Federated Learning for Power Electronics Prognostics},
  author={Rajajayaruban, T},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.24946454},
  url={https://doi.org/10.5281/zenodo.24946454}
}
```

## Contributing

Contributions, issues and feature requests are welcome.

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`.
3. Commit your changes and open a pull request.

Please use the [issue tracker](https://github.com/rajajayarubantt/VoltLife-FL/issues) for bugs and ideas.

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- [NASA Prognostics Center of Excellence](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/) for the IGBT accelerated aging dataset.
- [Flower](https://flower.ai/) for the federated learning framework.
- [PyTorch](https://pytorch.org/) for the deep learning backend.

<div align="center">
<sub>Built for the future of predictive maintenance in power electronics.</sub>
</div>