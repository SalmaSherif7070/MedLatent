"""Evaluation utilities for comparing AE and VAE reconstruction quality.

This module computes per-class MSE metrics and produces a summary table
and bar chart comparing AE vs VAE performance across all anatomical
regions.

Typical usage::

    from src.evaluate import compute_class_mse, build_summary_table, plot_summary_bar_chart

    summary = {}
    for cls in CLASS_NAMES:
        summary[cls] = compute_class_mse(ae, vae_enc, vae_dec, datasets[cls]["test"])
    df = build_summary_table(summary)
    plot_summary_bar_chart(df)
"""

import pathlib
from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model


def compute_class_mse(
    ae: Model,
    vae_enc: Model,
    vae_dec: Model,
    test_dataset: tf.data.Dataset,
    max_batches: int = 10,
) -> Dict[str, float]:
    """Compute mean-squared-error for both AE and VAE on a test dataset.

    Args:
        ae:           Compiled autoencoder model.
        vae_enc:      VAE encoder (outputs ``mean``, ``log_var``, ``z``).
        vae_dec:      VAE decoder.
        test_dataset: A ``tf.data.Dataset`` of image batches.
        max_batches:  Number of batches to average over.

    Returns:
        A dict with keys ``"ae_mse"`` and ``"vae_mse"``.
    """
    ae_mses: list[float] = []
    vae_mses: list[float] = []

    for imgs in test_dataset.take(max_batches):
        ae_recon: np.ndarray = ae.predict(imgs, verbose=0)
        _, _, z = vae_enc.predict(imgs, verbose=0)
        vae_recon: np.ndarray = vae_dec.predict(z, verbose=0)
        imgs_np: np.ndarray = imgs.numpy()

        ae_mses.append(float(np.mean((imgs_np - ae_recon) ** 2)))
        vae_mses.append(float(np.mean((imgs_np - vae_recon) ** 2)))

    return {
        "ae_mse": float(np.mean(ae_mses)),
        "vae_mse": float(np.mean(vae_mses)),
    }


def build_summary_table(
    summary: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """Build a pandas DataFrame summarising AE/VAE MSE for every class.

    Args:
        summary: Nested dict ``{class_name: {"ae_mse": …, "vae_mse": …}}``.

    Returns:
        A ``DataFrame`` indexed by class name with columns
        ``"AE MSE"`` and ``"VAE MSE"``.
    """
    df: pd.DataFrame = pd.DataFrame(
        [
            {"Class": cls, "AE MSE": v["ae_mse"], "VAE MSE": v["vae_mse"]}
            for cls, v in summary.items()
        ]
    ).set_index("Class")
    return df


def plot_summary_bar_chart(
    df: pd.DataFrame,
    save_path: Optional[Union[str, pathlib.Path]] = None,
) -> None:
    """Plot a grouped bar chart of AE vs VAE MSE for all classes.

    Args:
        df:        Summary DataFrame from :func:`build_summary_table`.
        save_path: If given, save the figure to this path.
    """
    x: np.ndarray = np.arange(len(df))
    width: float = 0.35

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - width / 2, df["AE MSE"], width, label="AE", color="steelblue")
    ax.bar(x + width / 2, df["VAE MSE"], width, label="VAE", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=20, ha="right")
    ax.set_ylabel("Test MSE")
    ax.set_title("Reconstruction MSE – AE vs VAE per Anatomical Region")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
