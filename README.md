# scChord

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**scChord** is a deep learning framework for predicting protein expression from single-cell RNA sequencing data using Conditional Flow Matching (CFM). It bridges the gap between transcriptomics and proteomics by learning a generative flow that maps RNA representations to protein expression patterns.

## 🔬 Overview

scChord employs a two-stage training approach:

1. **Stage 1: ProteinVAE** - A Variational Autoencoder that learns a compact latent representation of protein expression data.
2. **Stage 2: CFM (Conditional Flow Matching)** - A flow-based generative model that learns to generate protein latent representations conditioned on RNA expression.

### Key Features

- **Two-stage training pipeline**: Decoupled learning of protein representation and RNA-to-protein mapping
- **Conditional Flow Matching**: State-of-the-art generative modeling with ODE-based sampling
- **Classifier-Free Guidance (CFG)**: Improved generation quality with tunable guidance scale
- **Multiple distribution types**: Support for Gaussian, Negative Binomial (NB), and Zero-Inflated NB (ZINB)
- **Cross-dataset generalization**: Training and evaluation on different datasets
- **Batch effect correction**: Built-in batch embedding for handling multi-batch data

## 📋 Requirements

```
torch>=2.0.0
torchdiffeq>=0.2.3
scanpy>=1.9.0
anndata>=0.9.0
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
tqdm>=4.62.0
```

## 🚀 Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## 📁 Project Structure

```
scChord/
├── data.py                 # Data loading and preprocessing
├── models.py               # Model architectures (ProteinVAE, RNAEncoder, FlowNet)
├── train_stage1_vae.py     # Stage 1: ProteinVAE training
├── train_stage2_cfm.py     # Stage 2: CFM training
├── infer.py                # Inference script
├── metrics.py              # Evaluation metrics (PCC, CMD, RMSE)
├── visualization.py        # Visualization utilities
├── plot_density_histograms.py  # Density histogram plotting
├── run.sh                  # Training and inference script
├── requirements.txt        # Python dependencies
├── ComputeMetrics.ipynb    # Jupyter notebook for metrics computation
└── pipeline/               # Baseline methods for comparison
    ├── utils.py
    ├── RunscVAEIT.py
    ├── RuntotalVI.py
    └── ...
```

## 📊 Data Format

scChord expects input data in AnnData (`.h5ad`) format with:

- **adata.X**: RNA expression matrix (cells × genes)
- **adata.obsm['protein_expression']**: Protein expression matrix (cells × proteins)
- **adata.obs['batch_id']** (optional): Batch information for batch correction

## 🎯 Usage

### Quick Start

```bash
# Run the full training pipeline
bash run.sh
```

### Stage 1: Train ProteinVAE

```bash
python train_stage1_vae.py \
    --data_path ./data/your_data.h5ad \
    --output_dir ./outputs/stage1 \
    --device cuda:0 \
    --epochs 600 \
    --batch_size 512 \
    --dz 32 \
    --dist_type Gaussian
```

### Stage 2: Train CFM

```bash
python train_stage2_cfm.py \
    --data_path ./data/your_data.h5ad \
    --vae_path ./outputs/stage1/vae_best.pt \
    --output_dir ./outputs/stage2 \
    --device cuda:0 \
    --epochs 200 \
    --dc 512 \
    --cfg_scale 3.0 \
    --ode_method dopri5
```

### Inference

```bash
python infer.py \
    --data_path ./data/test_data.h5ad \
    --vae_path ./outputs/stage1/vae_best.pt \
    --flow_path ./outputs/stage2/flow_best.pt \
    --output_dir ./outputs/inference \
    --cfg_scale 2.0
```

## ⚙️ Key Parameters

### Stage 1 (ProteinVAE)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dz` | Latent dimension | 32 |
| `--hidden_dims` | Encoder/Decoder hidden dimensions | [256, 256] |
| `--beta_kl` | KL divergence weight | 1.0 |
| `--dist_type` | Output distribution (Gaussian/NB/ZINB) | ZINB |

### Stage 2 (CFM)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dc` | Condition vector dimension | 512 |
| `--flow_n_blocks` | Number of AdaLN blocks | 4 |
| `--p_uncond` | Unconditional training probability | 0.15 |
| `--lambda_cons` | Consistency loss weight | 0.1 |
| `--cfg_scale` | Classifier-Free Guidance scale | 2.0 |
| `--ode_method` | ODE solver (dopri5/rk4/euler) | dopri5 |

## 📈 Evaluation Metrics

scChord evaluates predictions using:

- **PCC (Pearson Correlation Coefficient)**: Per-protein and per-cell correlations
- **CMD (Correlation Matrix Distance)**: Cell-cell and protein-protein structure preservation
- **RMSE (Root Mean Square Error)**: Overall prediction accuracy

## 🔧 Training Modes

### Single-Dataset Mode
Random split of one dataset into training and test sets:

```bash
python train_stage1_vae.py --data_path ./data/dataset.h5ad --train_ratio 0.8
```

### Cross-Dataset Mode
Train on one dataset, evaluate on another:

```bash
python train_stage1_vae.py \
    --data_path ./data/train_dataset.h5ad \
    --test_data_path ./data/test_dataset.h5ad
```

## 🏗️ Architecture

### ProteinVAE
- **Encoder**: MLP with batch normalization and residual connections
- **Decoder**: Symmetric MLP architecture
- **Batch Correction**: Learnable batch embeddings

### FlowNet
- **Architecture**: DiT-style with Adaptive Layer Normalization (AdaLN)
- **Time Embedding**: Sinusoidal positional encoding
- **Conditioning**: RNA features + time + batch embeddings

### RNAEncoder
- **Architecture**: Deep MLP with dropout
- **Output**: Condition vector for FlowNet
