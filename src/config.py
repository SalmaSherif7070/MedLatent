"""Central configuration for the MedLatent project.

All hyperparameters, directory paths, and reproducibility settings are
defined here so that every other module imports from a single source
of truth.
"""

import pathlib
import warnings
from typing import Final

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: Final[int] = 42
"""Global random seed used across NumPy and TensorFlow."""


def set_seeds(seed: int = SEED) -> None:
    """Set random seeds for NumPy and TensorFlow to ensure reproducibility.

    Args:
        seed: Integer seed value.  Defaults to the module-level ``SEED``.
    """
    np.random.seed(seed)
    tf.random.set_seed(seed)


# Silence non-critical warnings on import
warnings.filterwarnings("ignore")
set_seeds()

# ---------------------------------------------------------------------------
# Image & Training Hyperparameters
# ---------------------------------------------------------------------------
IMG_SIZE: Final[int] = 64
"""Spatial resolution (height == width) that every image is resized to."""

CHANNELS: Final[int] = 1
"""Number of colour channels (1 = grayscale)."""

BATCH_SIZE: Final[int] = 64
"""Mini-batch size for ``tf.data.Dataset`` pipelines."""

LATENT_DIM: Final[int] = 2
"""Dimensionality of the latent space (2-D for easy visualisation)."""

AE_EPOCHS: Final[int] = 20
"""Default number of training epochs for the standard Autoencoder."""

VAE_EPOCHS: Final[int] = 20
"""Default number of training epochs for the Variational Autoencoder."""

NOISE_FACTOR: Final[float] = 0.3
"""Standard deviation of additive Gaussian noise for the denoising AE."""

# ---------------------------------------------------------------------------
# Anatomical Class Names
# ---------------------------------------------------------------------------
CLASS_NAMES: Final[list[str]] = [
    "AbdomenCT",
    "BreastMRI",
    "CXR",
    "ChestCT",
    "Hand",
    "HeadCT",
]
"""The six anatomical regions present in Medical MNIST."""

# ---------------------------------------------------------------------------
# Directory Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent.parent
"""Absolute path to the repository root (one level above ``src/``)."""

DATA_RAW_DIR: Final[pathlib.Path] = PROJECT_ROOT / "data" / "raw"
"""Directory where raw Medical MNIST class folders are expected."""

DATA_PROCESSED_DIR: Final[pathlib.Path] = PROJECT_ROOT / "data" / "processed"
"""Directory for any preprocessed / cached data artefacts."""

MODELS_DIR: Final[pathlib.Path] = PROJECT_ROOT / "models"
"""Directory where trained model weights and metadata are saved."""

ASSETS_DIR: Final[pathlib.Path] = PROJECT_ROOT / "assets"
"""Directory where generated plots and figures are saved."""
