"""MedLatent — Learning Latent Representations of Medical Images with Autoencoders.

This package provides modular components for training Autoencoders (AE) and
Variational Autoencoders (VAE) on the Medical MNIST dataset, with per-class
training, evaluation, and visualisation utilities.
"""

__version__: str = "0.1.0"

from src.config import (
    AE_EPOCHS,
    BATCH_SIZE,
    CHANNELS,
    CLASS_NAMES,
    IMG_SIZE,
    LATENT_DIM,
    NOISE_FACTOR,
    VAE_EPOCHS,
)
from src.data_processing import (
    add_noise,
    build_class_dataset,
    load_all_class_datasets,
    load_and_preprocess,
)
from src.model import (
    Sampling,
    build_autoencoder,
    build_decoder,
    build_encoder,
    build_vae_decoder,
    build_vae_encoder,
    vae_loss,
)
from src.train import (
    save_model_with_metadata,
    train_ae_for_class,
    train_vae_for_class,
)

__all__: list[str] = [
    # Config
    "IMG_SIZE",
    "CHANNELS",
    "BATCH_SIZE",
    "LATENT_DIM",
    "AE_EPOCHS",
    "VAE_EPOCHS",
    "NOISE_FACTOR",
    "CLASS_NAMES",
    # Data
    "load_and_preprocess",
    "build_class_dataset",
    "load_all_class_datasets",
    "add_noise",
    # Models
    "build_encoder",
    "build_decoder",
    "build_autoencoder",
    "Sampling",
    "build_vae_encoder",
    "build_vae_decoder",
    "vae_loss",
    # Training
    "train_ae_for_class",
    "train_vae_for_class",
    "save_model_with_metadata",
]
