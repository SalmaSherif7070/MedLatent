"""Training routines for AE and VAE models.

This module provides high-level functions that train an Autoencoder or a
Variational Autoencoder on a single anatomical class and optionally persist
the resulting weights with version-tagged metadata.

Typical usage::

    from src.data_processing import load_all_class_datasets
    from src.train import train_ae_for_class, train_vae_for_class

    datasets = load_all_class_datasets("data/raw")
    ae, enc, dec, hist = train_ae_for_class("AbdomenCT", datasets["AbdomenCT"])
    vae_enc, vae_dec, vhist = train_vae_for_class("AbdomenCT", datasets["AbdomenCT"])
"""

import json
import pathlib
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, callbacks, optimizers

from src.config import AE_EPOCHS, LATENT_DIM, MODELS_DIR, VAE_EPOCHS
from src.model import (
    build_autoencoder,
    build_vae_decoder,
    build_vae_encoder,
    vae_loss,
)


# ---------------------------------------------------------------------------
# AE training
# ---------------------------------------------------------------------------


def train_ae_for_class(
    class_name: str,
    datasets: Dict[str, tf.data.Dataset],
    latent_dim: int = LATENT_DIM,
    epochs: int = AE_EPOCHS,
    paired: bool = False,
) -> Tuple[Model, Model, Model, tf.keras.callbacks.History]:
    """Train a standard autoencoder on a single anatomical class.

    Args:
        class_name: Human-readable class label (used for logging).
        datasets:   Dict with ``"train"`` and ``"test"`` keys, each mapping
                    to a ``tf.data.Dataset`` of image batches.
        latent_dim: Latent-space dimensionality.
        epochs:     Number of training epochs.
        paired:     If ``True`` the dataset already yields ``(input, target)``
                    pairs (e.g. for denoising).  If ``False`` the dataset
                    yields images only and is mapped to ``(x, x)``.

    Returns:
        A four-tuple ``(autoencoder, encoder, decoder, history)``.
    """
    print(f"\nAE -> {class_name}")
    ae, encoder, decoder = build_autoencoder(latent_dim)

    if paired:
        train = datasets["train"]
        test = datasets["test"]
    else:
        train = datasets["train"].map(lambda x: (x, x))
        test = datasets["test"].map(lambda x: (x, x))

    def _log_every_5(epoch: int, logs: Dict[str, float]) -> None:
        """Print training metrics every 5 epochs."""
        if (epoch + 1) % 5 == 0:
            print(
                f"  ep {epoch + 1:02d}/{epochs}  "
                f"loss={logs['loss']:.4f}  val={logs['val_loss']:.4f}"
            )

    history: tf.keras.callbacks.History = ae.fit(
        train,
        epochs=epochs,
        validation_data=test,
        verbose=0,
        callbacks=[callbacks.LambdaCallback(on_epoch_end=_log_every_5)],
    )
    return ae, encoder, decoder, history


# ---------------------------------------------------------------------------
# VAE training
# ---------------------------------------------------------------------------


def train_vae_for_class(
    class_name: str,
    datasets: Dict[str, tf.data.Dataset],
    latent_dim: int = LATENT_DIM,
    epochs: int = VAE_EPOCHS,
) -> Tuple[Model, Model, Dict[str, list]]:
    """Train a Variational Autoencoder on a single anatomical class.

    Uses a custom ``tf.GradientTape`` loop so that the KL-divergence term
    can be computed alongside the reconstruction loss.

    Args:
        class_name: Human-readable class label (used for logging).
        datasets:   Dict with ``"train"`` and ``"test"`` keys.
        latent_dim: Latent-space dimensionality.
        epochs:     Number of training epochs.

    Returns:
        A three-tuple ``(vae_encoder, vae_decoder, history_dict)`` where
        *history_dict* has keys ``"total"``, ``"recon"``, and ``"kl"``,
        each mapping to a list of per-epoch mean values.
    """
    print(f"\nVAE -> {class_name}")
    enc: Model = build_vae_encoder(latent_dim)
    dec: Model = build_vae_decoder(latent_dim)
    opt: optimizers.Adam = optimizers.Adam(1e-3)
    hist: Dict[str, list] = {"total": [], "recon": [], "kl": []}

    for epoch in range(1, epochs + 1):
        totals: list[float] = []
        recons: list[float] = []
        kls: list[float] = []

        for imgs in datasets["train"]:
            with tf.GradientTape() as tape:
                mean, log_var, z = enc(imgs, training=True)
                x_recon = dec(z, training=True)
                total, recon, kl = vae_loss(imgs, x_recon, mean, log_var)

            trainable_vars = enc.trainable_variables + dec.trainable_variables
            grads = tape.gradient(total, trainable_vars)
            opt.apply_gradients(zip(grads, trainable_vars))

            totals.append(total.numpy())
            recons.append(recon.numpy())
            kls.append(kl.numpy())

        hist["total"].append(float(np.mean(totals)))
        hist["recon"].append(float(np.mean(recons)))
        hist["kl"].append(float(np.mean(kls)))

        if epoch % 5 == 0:
            print(
                f"  ep {epoch:02d}/{epochs}  "
                f"loss={hist['total'][-1]:.1f}  "
                f"recon={hist['recon'][-1]:.1f}  "
                f"kl={hist['kl'][-1]:.2f}"
            )

    return enc, dec, hist


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------


def save_model_with_metadata(
    model: Model,
    name: str,
    version: int = 1,
    save_dir: Optional[Union[str, pathlib.Path]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    """Save a Keras model to disk alongside a JSON metadata sidecar.

    The model is saved as ``<name>_v<version>.h5`` and metadata is written
    to ``<name>_v<version>_meta.json``.

    Args:
        model:    The Keras model to save.
        name:     Base name for the file (e.g. ``"abdomenct_ae"``).
        version:  Integer model version for reproducibility tracking.
        save_dir: Target directory.  Defaults to ``MODELS_DIR``.
        metadata: Extra key/value pairs to include in the JSON sidecar
                  (e.g. training parameters, dataset info).

    Returns:
        The ``pathlib.Path`` of the saved ``.h5`` file.
    """
    if save_dir is None:
        save_dir = MODELS_DIR
    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    stem: str = f"{name}_v{version}"
    model_path: pathlib.Path = save_dir / f"{stem}.h5"
    meta_path: pathlib.Path = save_dir / f"{stem}_meta.json"

    model.save(model_path)

    meta: Dict[str, Any] = {
        "name": name,
        "version": version,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "model_file": model_path.name,
    }
    if metadata:
        meta.update(metadata)

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    print(f"  Saved {model_path.name}  +  {meta_path.name}")
    return model_path
