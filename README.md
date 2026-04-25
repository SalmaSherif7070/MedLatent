# MedLatent

### Learning Latent Representations of Medical Images with Autoencoders

MedLatent trains a separate **Autoencoder (AE)** and **Variational Autoencoder (VAE)** for each of the six anatomical regions in the Medical MNIST dataset, giving a clean side-by-side view of how each model learns to compress and reconstruct region-specific medical imagery.

---

## Project Structure

```
MedLatent/
├── main.py                  # CLI entry point — runs the full pipeline
├── download_data.py         # Download Medical MNIST (Google Drive / Kaggle)
├── requirements.txt         # Pinned dependencies
├── pyproject.toml           # Black / isort formatter config
├── setup.cfg                # flake8, pylint, pytest config
├── .gitignore
│
├── src/                     # Core library
│   ├── __init__.py          # Package exports
│   ├── config.py            # Hyperparameters, paths, seeds
│   ├── data_processing.py   # tf.data pipelines, noise augmentation
│   ├── model.py             # AE & VAE model builders
│   ├── train.py             # Training loops + model saving
│   ├── visualization.py     # Plotting helpers
│   └── evaluate.py          # MSE computation & summary charts
│
├── notebooks/               # Original Kaggle notebook
│   └── notebook1434ee1839.ipynb
│
├── data/
│   ├── raw/                 # Raw Medical MNIST images (download here)
│   └── processed/           # Preprocessed data artefacts
│
├── models/                  # Saved model weights + metadata JSON
│
├── assets/                  # Generated plots and figures
│
└── tests/                   # Unit tests
    ├── __init__.py
    ├── test_model.py
    ├── test_data_processing.py
    └── test_visualization.py
```

---

## Dataset

**Medical MNIST** — [Kaggle](https://www.kaggle.com/datasets/andrewmvd/medical-mnist)

Six anatomical classes, each containing grayscale 64×64 images:

| Class | Description |
|---|---|
| AbdomenCT | Abdominal CT scans |
| BreastMRI | Breast MRI scans |
| CXR | Chest X-rays |
| ChestCT | Chest CT scans |
| Hand | Hand X-rays |
| HeadCT | Head CT scans |

After downloading, the folder structure under `data/raw/` should be:

```
data/raw/
├── AbdomenCT/
├── BreastMRI/
├── CXR/
├── ChestCT/
├── Hand/
└── HeadCT/
```

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

**Option A — Google Drive** (from the shared link):
```bash
python download_data.py --method gdrive
```

**Option B — Kaggle CLI** (requires `~/.kaggle/kaggle.json`):
```bash
python download_data.py --method kaggle
```

**Option C — Manual**: download from [Google Drive](https://drive.google.com/drive/u/0/folders/1tGh4B1oM3dRjTiFc12BPY3GMi3shu3Tf) or [Kaggle](https://www.kaggle.com/datasets/andrewmvd/medical-mnist), extract into `data/raw/`.

---

## Usage

### Train all six classes (full pipeline)

```bash
python main.py --data-dir data/raw
```

### Quick smoke test on one class

```bash
python main.py --data-dir data/raw --classes AbdomenCT --ae-epochs 2 --vae-epochs 2
```

### Save plots and models

```bash
python main.py --data-dir data/raw --save-plots --save-models
```

### All CLI options

```bash
python main.py --help
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

## Linting & Formatting

```bash
# Format code
python -m black src/ tests/ main.py download_data.py

# Lint
python -m flake8 src/ tests/ main.py download_data.py
python -m pylint src/ tests/ main.py download_data.py
```

---

## Module Reference

| Module | Description |
|---|---|
| `src/config.py` | All hyperparameters (`IMG_SIZE`, `LATENT_DIM`, `BATCH_SIZE`, etc.), directory paths, and seed-setting |
| `src/data_processing.py` | `load_and_preprocess`, `build_class_dataset`, `load_all_class_datasets`, `add_noise` |
| `src/model.py` | `build_encoder`, `build_decoder`, `build_autoencoder`, `Sampling`, `build_vae_encoder`, `build_vae_decoder`, `vae_loss` |
| `src/train.py` | `train_ae_for_class`, `train_vae_for_class`, `save_model_with_metadata` |
| `src/visualization.py` | `plot_reconstruction`, `plot_denoising`, `plot_vae_reconstruction`, `plot_samples`, `plot_latent_space`, `plot_latent_manifold`, `plot_training_curves`, `generate_samples`, `get_latent_codes` |
| `src/evaluate.py` | `compute_class_mse`, `build_summary_table`, `plot_summary_bar_chart` |

---

## What Each Per-Class Run Produces

Running the pipeline for any anatomical region generates:

- **Loss curves** — AE reconstruction loss, VAE total/reconstruction loss, VAE KL divergence
- **AE reconstruction** — original vs reconstructed images
- **AE denoising** — noisy input vs cleaned output (Gaussian noise, σ = 0.3)
- **VAE reconstruction** — original vs reconstructed images
- **VAE generated samples** — 16 new images sampled from the prior N(0, I)
- **Latent space scatter** — AE and VAE 2-D latent codes side by side
- **VAE latent manifold** — 10×10 grid of decoded images across the z₁ × z₂ plane

---

## Key Hyperparameters

| Parameter | Default | Notes |
|---|---|---|
| `IMG_SIZE` | 64 | Input image resolution |
| `LATENT_DIM` | 2 | 2-D so latent space can be plotted directly |
| `BATCH_SIZE` | 64 | |
| `AE_EPOCHS` | 20 | |
| `VAE_EPOCHS` | 20 | |
| `NOISE_FACTOR` | 0.3 | Standard deviation of Gaussian noise for denoising |

---

## Architecture

Both models share the same convolutional backbone.

**Encoder** `64×64×1 → 32×32 → 16×16 → 8×8 → flatten → Dense(LATENT_DIM)`

**Decoder** `LATENT_DIM → Dense → 8×8×128 → 16×16 → 32×32 → 64×64×1`

The only difference between AE and VAE is the bottleneck — the VAE encoder outputs `mean` and `log_var` and samples `z` via the reparameterisation trick (`z = mean + exp(0.5 * log_var) * ε`), with the KL divergence term added to the loss.

---

## AE vs VAE — Key Differences

| | AE | VAE |
|---|---|---|
| Latent space | Deterministic | Probabilistic N(μ, σ²) |
| Loss | MSE | Binary cross-entropy + KL divergence |
| Can generate new images | No | Yes — sample from N(0, I) |
| Latent space structure | Unregularised, can have gaps | Smooth and continuous |
| Reconstruction sharpness | Higher | Slightly blurrier |

---

## Coding Conventions

This project follows:

- **PEP 8** — enforced via `flake8` and `black`
- **PEP 257** — all modules, classes, and functions have docstrings
- **Type hints** — all function signatures use `typing` annotations
- **Import ordering** — stdlib → third-party → local (enforced by `isort`)
- **Model versioning** — saved as `<name>_v<N>.h5` with JSON metadata sidecar
- **Data organisation** — raw data in `data/raw/`, processed in `data/processed/`
