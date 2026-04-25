# MedLatent
### Learning Latent Representations of Medical Images with Autoencoders

MedLatent trains a separate **Autoencoder (AE)** and **Variational Autoencoder (VAE)** for each of the six anatomical regions in the Medical MNIST dataset, giving a clean side-by-side view of how each model learns to compress and reconstruct region-specific medical imagery.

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

Upload the dataset to Google Drive and extract it so the folder structure looks like:

```
medical_mnist/
├── AbdomenCT/
├── BreastMRI/
├── CXR/
├── ChestCT/
├── Hand/
└── HeadCT/
```

---

## Setup

1. Open the notebook in Google Colab
2. Upload the Medical MNIST dataset to your Google Drive
3. Uncomment the Drive mount line at the top of Cell 2
4. Set `DATA_DIR` to your dataset path, e.g. `/content/drive/MyDrive/medical_mnist`
5. Run all cells top to bottom

**Requirements** — all pre-installed on Colab:
- TensorFlow 2.x
- NumPy
- Matplotlib
- Pandas

---

## Notebook Structure

| Section | Description |
|---|---|
| 1. Imports & Config | All hyperparameters in one place |
| 2. Data Loading | `tf.data` pipeline, one dataset per class |
| 3. Model Builders | `build_encoder`, `build_decoder`, `build_autoencoder`, `build_vae_encoder`, `build_vae_decoder`, `vae_loss` |
| 4. Visualisation Helpers | `plot_reconstruction`, `add_noise`, `get_latent_codes`, `plot_latent_manifold`, `generate_samples` |
| 5. Training Functions | `train_ae_for_class`, `train_vae_for_class` |
| 6. Per-Class Training | One cell per anatomical region — runs both models and produces all plots |
| 7. Final Summary | MSE comparison bar chart across all six classes |

---

## What Each Per-Class Cell Produces

Running the cell for any anatomical region gives you:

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
