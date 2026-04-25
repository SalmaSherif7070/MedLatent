"""Visualisation helpers for reconstruction, latent-space, and generation plots.

Every function in this module either displays a Matplotlib figure (via
``plt.show()``) or returns data suitable for downstream plotting.  When an
optional *save_path* is provided the figure is also written to disk.

Typical usage::

    from src.visualization import plot_reconstruction, plot_latent_manifold

    plot_reconstruction(autoencoder, test_dataset, title="AE Reconstruction")
    plot_latent_manifold(decoder, latent_dim=2)
"""

import pathlib
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model

from src.config import NOISE_FACTOR


# ---------------------------------------------------------------------------
# Reconstruction plots
# ---------------------------------------------------------------------------


def plot_reconstruction(
    model: Model,
    dataset: tf.data.Dataset,
    n: int = 8,
    title: str = "Reconstruction",
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Plot original images and their reconstructions side by side.

    Args:
        model:     A Keras model that maps images → reconstructed images.
        dataset:   A ``tf.data.Dataset`` of image batches.
        n:         Number of images to display.
        title:     Figure super-title.
        save_path: If given, save the figure to this path.
    """
    for imgs in dataset.take(1):
        originals: np.ndarray = imgs[:n].numpy()
        recons: np.ndarray = model.predict(imgs[:n], verbose=0)

    fig, axes = plt.subplots(2, n, figsize=(n * 2, 4))
    for i in range(n):
        axes[0, i].imshow(originals[i, ..., 0], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(recons[i, ..., 0], cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=11)
    axes[1, 0].set_ylabel("Reconstructed", fontsize=11)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Latent-space utilities
# ---------------------------------------------------------------------------


def get_latent_codes(
    encoder: Model,
    dataset: tf.data.Dataset,
    is_vae: bool = False,
    max_batches: int = 30,
) -> np.ndarray:
    """Extract latent codes from an encoder over multiple batches.

    Args:
        encoder:     The encoder model (standard AE or VAE).
        dataset:     A ``tf.data.Dataset`` of image batches.
        is_vae:      If ``True``, only the *mean* output of the VAE
                     encoder is used (index 0 of the three-element output).
        max_batches: Maximum number of batches to process.

    Returns:
        A 2-D NumPy array of shape ``(N, latent_dim)``.
    """
    zs: list[np.ndarray] = []
    for imgs in dataset.take(max_batches):
        if is_vae:
            mean, _, _ = encoder.predict(imgs, verbose=0)
            zs.append(mean)
        else:
            zs.append(encoder.predict(imgs, verbose=0))
    return np.concatenate(zs)


def plot_latent_manifold(
    decoder: Model,
    latent_dim: int,
    grid_size: int = 10,
    z_range: float = 3.0,
    title: str = "Latent Manifold",
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Render a grid of decoded images sampled uniformly across the latent space.

    Only meaningful when ``latent_dim == 2``.

    Args:
        decoder:   The decoder model.
        latent_dim: Dimensionality of the latent space (should be 2).
        grid_size: Number of images per axis.
        z_range:   Symmetric range ``[-z_range, z_range]`` to sweep.
        title:     Figure super-title.
        save_path: If given, save the figure to this path.
    """
    fig, axes = plt.subplots(
        grid_size, grid_size, figsize=(grid_size * 1.4, grid_size * 1.4)
    )
    z1_vals: np.ndarray = np.linspace(-z_range, z_range, grid_size)
    z2_vals: np.ndarray = np.linspace(z_range, -z_range, grid_size)

    for r, z2 in enumerate(z2_vals):
        for c, z1 in enumerate(z1_vals):
            img: np.ndarray = decoder.predict(
                np.array([[z1, z2]], dtype="float32"), verbose=0
            )[0, ..., 0]
            axes[r, c].imshow(img, cmap="gray")
            axes[r, c].axis("off")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Sample generation
# ---------------------------------------------------------------------------


def generate_samples(
    decoder: Model, latent_dim: int, n: int = 16
) -> np.ndarray:
    """Generate new images by sampling from a standard normal prior.

    Args:
        decoder:    The decoder model.
        latent_dim: Dimensionality of the latent space.
        n:          Number of images to generate.

    Returns:
        A NumPy array of shape ``(n, IMG_SIZE, IMG_SIZE, CHANNELS)``.
    """
    z: np.ndarray = np.random.normal(size=(n, latent_dim)).astype("float32")
    return decoder.predict(z, verbose=0)


def plot_samples(
    samples: np.ndarray,
    title: str = "Generated Samples",
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Display a grid of generated image samples.

    Args:
        samples:   Array of images, shape ``(N, H, W, C)``.
        title:     Figure super-title.
        save_path: If given, save the figure to this path.
    """
    cols: int = min(len(samples), 8)
    rows: int = int(np.ceil(len(samples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))

    for ax, img in zip(np.array(axes).flat, samples):
        ax.imshow(img[..., 0], cmap="gray")
        ax.axis("off")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Training-curve plots
# ---------------------------------------------------------------------------


def plot_training_curves(
    ae_hist: tf.keras.callbacks.History,
    vae_hist: dict,
    class_name: str,
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Plot AE loss, VAE loss, and VAE KL divergence for one class.

    Args:
        ae_hist:    Keras ``History`` object from ``ae.fit()``.
        vae_hist:   Dict with ``"total"``, ``"recon"``, and ``"kl"`` lists.
        class_name: Anatomical class label (used in titles).
        save_path:  If given, save the figure to this path.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 3))

    axes[0].plot(ae_hist.history["loss"], label="Train")
    axes[0].plot(ae_hist.history["val_loss"], label="Val")
    axes[0].set_title(f"{class_name} - AE Loss")
    axes[0].legend()

    axes[1].plot(vae_hist["recon"], label="Recon")
    axes[1].plot(vae_hist["total"], label="Total")
    axes[1].set_title(f"{class_name} - VAE Loss")
    axes[1].legend()

    axes[2].plot(vae_hist["kl"], color="orange")
    axes[2].set_title(f"{class_name} - VAE KL Divergence")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_denoising(
    noisy_imgs: np.ndarray,
    denoised: np.ndarray,
    class_name: str,
    n: int = 8,
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Plot noisy inputs alongside their denoised reconstructions.

    Args:
        noisy_imgs: Noisy images, shape ``(>=n, H, W, C)``.
        denoised:   Denoised images, same shape.
        class_name: Anatomical class label (used in the title).
        n:          Number of image pairs to display.
        save_path:  If given, save the figure to this path.
    """
    fig, axes = plt.subplots(2, n, figsize=(n * 2, 4))
    for i in range(n):
        axes[0, i].imshow(noisy_imgs[i, ..., 0], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(denoised[i, ..., 0], cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Noisy", fontsize=11)
    axes[1, 0].set_ylabel("Denoised", fontsize=11)
    fig.suptitle(f"{class_name} - AE Denoising", fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_vae_reconstruction(
    sample: np.ndarray,
    recons: np.ndarray,
    class_name: str,
    n: int = 8,
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Plot original images vs VAE reconstructions.

    Args:
        sample:     Original images, shape ``(>=n, H, W, C)``.
        recons:     VAE-reconstructed images, same shape.
        class_name: Anatomical class label (used in the title).
        n:          Number of image pairs to display.
        save_path:  If given, save the figure to this path.
    """
    fig, axes = plt.subplots(2, n, figsize=(n * 2, 4))
    for i in range(n):
        axes[0, i].imshow(sample[i, ..., 0], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(recons[i, ..., 0], cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=11)
    axes[1, 0].set_ylabel("Reconstructed", fontsize=11)
    fig.suptitle(f"{class_name} - VAE Reconstruction", fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_latent_space(
    ae_z: np.ndarray,
    vae_z: np.ndarray,
    class_name: str,
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Plot AE and VAE 2-D latent codes side by side.

    Args:
        ae_z:       AE latent codes, shape ``(N, 2)``.
        vae_z:      VAE latent codes (mean), shape ``(N, 2)``.
        class_name: Anatomical class label (used in titles).
        save_path:  If given, save the figure to this path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, z, label in [(axes[0], ae_z, "AE"), (axes[1], vae_z, "VAE")]:
        ax.scatter(z[:, 0], z[:, 1], s=8, alpha=0.5, color="steelblue")
        ax.set_title(f"{class_name} - {label} Latent Space")
        ax.set_xlabel("z1")
        ax.set_ylabel("z2")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
