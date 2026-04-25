"""MedLatent — CLI entry point.

Orchestrates the full pipeline: data loading → per-class AE/VAE training →
model saving → visualisation → MSE evaluation summary.

Usage examples::

    # Train all six classes with default settings
    python main.py --data-dir data/raw

    # Quick smoke-test on one class with 2 epochs
    python main.py --data-dir data/raw --classes AbdomenCT --ae-epochs 2 --vae-epochs 2

    # Save plots to assets/
    python main.py --data-dir data/raw --save-plots
"""

import argparse
import sys
from typing import Dict, List, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model

from src.config import (
    AE_EPOCHS,
    ASSETS_DIR,
    BATCH_SIZE,
    CLASS_NAMES,
    LATENT_DIM,
    MODELS_DIR,
    VAE_EPOCHS,
    set_seeds,
)
from src.data_processing import add_noise, load_all_class_datasets
from src.evaluate import build_summary_table, compute_class_mse, plot_summary_bar_chart
from src.train import save_model_with_metadata, train_ae_for_class, train_vae_for_class
from src.visualization import (
    generate_samples,
    get_latent_codes,
    plot_denoising,
    plot_latent_manifold,
    plot_latent_space,
    plot_reconstruction,
    plot_samples,
    plot_training_curves,
    plot_vae_reconstruction,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="MedLatent: Train AE & VAE on Medical MNIST",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Root directory containing class sub-folders.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Subset of classes to train. Defaults to all six.",
    )
    parser.add_argument("--latent-dim", type=int, default=LATENT_DIM)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--ae-epochs", type=int, default=AE_EPOCHS)
    parser.add_argument("--vae-epochs", type=int, default=VAE_EPOCHS)
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Save all generated plots to the assets/ directory.",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Save trained model weights + metadata to models/.",
    )
    return parser.parse_args(argv)


def run_class_pipeline(
    cls: str,
    datasets: dict,
    args: argparse.Namespace,
    summary: Dict[str, Dict[str, float]],
) -> None:
    """Run the full AE + VAE pipeline for a single anatomical class.

    Args:
        cls:      Class name (e.g. ``"AbdomenCT"``).
        datasets: The ``{"train": …, "test": …}`` dataset dict for *cls*.
        args:     Parsed CLI arguments.
        summary:  Mutable dict to accumulate MSE results into.
    """
    ds = datasets
    save = args.save_plots
    prefix = ASSETS_DIR / cls if save else None

    if save:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- AE Training ----
    ae, ae_enc, ae_dec, ae_hist = train_ae_for_class(
        cls, ds, latent_dim=args.latent_dim, epochs=args.ae_epochs
    )

    # ---- VAE Training ----
    vae_enc, vae_dec, vae_hist = train_vae_for_class(
        cls, ds, latent_dim=args.latent_dim, epochs=args.vae_epochs
    )

    # ---- Training curves ----
    plot_training_curves(
        ae_hist,
        vae_hist,
        cls,
        save_path=f"{prefix}_training_curves.png" if prefix else None,
    )

    # ---- AE Reconstruction ----
    plot_reconstruction(
        ae,
        ds["test"],
        title=f"{cls} - AE Reconstruction",
        save_path=f"{prefix}_ae_recon.png" if prefix else None,
    )

    # ---- AE Denoising ----
    ae_dn, _, _, _ = train_ae_for_class(
        f"{cls}_denoising",
        {
            "train": ds["train"].map(lambda x: (add_noise(x), x)),
            "test": ds["test"].map(lambda x: (add_noise(x), x)),
        },
        latent_dim=args.latent_dim,
        epochs=args.ae_epochs,
        paired=True,
    )
    for imgs in ds["test"].take(1):
        noisy_imgs: np.ndarray = add_noise(imgs[:8]).numpy()
        denoised: np.ndarray = ae_dn.predict(noisy_imgs, verbose=0)
    plot_denoising(
        noisy_imgs,
        denoised,
        cls,
        save_path=f"{prefix}_ae_denoising.png" if prefix else None,
    )

    # ---- VAE Reconstruction ----
    for imgs in ds["test"].take(1):
        sample: np.ndarray = imgs[:8].numpy()
        _, _, z = vae_enc.predict(imgs[:8], verbose=0)
        recons: np.ndarray = vae_dec.predict(z, verbose=0)
    plot_vae_reconstruction(
        sample,
        recons,
        cls,
        save_path=f"{prefix}_vae_recon.png" if prefix else None,
    )

    # ---- VAE Generated Samples ----
    plot_samples(
        generate_samples(vae_dec, args.latent_dim, n=16),
        title=f"{cls} - VAE Generated Samples",
        save_path=f"{prefix}_vae_samples.png" if prefix else None,
    )

    # ---- Latent Space ----
    ae_z: np.ndarray = get_latent_codes(ae_enc, ds["test"], is_vae=False)
    vae_z: np.ndarray = get_latent_codes(vae_enc, ds["test"], is_vae=True)
    plot_latent_space(
        ae_z,
        vae_z,
        cls,
        save_path=f"{prefix}_latent_space.png" if prefix else None,
    )

    # ---- VAE Latent Manifold ----
    plot_latent_manifold(
        vae_dec,
        args.latent_dim,
        title=f"{cls} - VAE Latent Manifold",
        save_path=f"{prefix}_vae_manifold.png" if prefix else None,
    )

    # ---- MSE ----
    mse = compute_class_mse(ae, vae_enc, vae_dec, ds["test"])
    summary[cls] = mse
    print(
        f"{cls}  AE MSE = {mse['ae_mse']:.5f}  VAE MSE = {mse['vae_mse']:.5f}"
    )

    # ---- Save models ----
    if args.save_models:
        meta = {
            "class": cls,
            "latent_dim": args.latent_dim,
            "ae_epochs": args.ae_epochs,
            "vae_epochs": args.vae_epochs,
        }
        save_model_with_metadata(ae, f"{cls.lower()}_ae", metadata=meta)
        save_model_with_metadata(vae_enc, f"{cls.lower()}_vae_enc", metadata=meta)
        save_model_with_metadata(vae_dec, f"{cls.lower()}_vae_dec", metadata=meta)


def main(argv: Optional[List[str]] = None) -> None:
    """Entry point for the MedLatent training pipeline.

    Args:
        argv: CLI argument list.  Defaults to ``sys.argv[1:]``.
    """
    args: argparse.Namespace = parse_args(argv)
    set_seeds()

    classes: List[str] = args.classes if args.classes else CLASS_NAMES
    print(f"Classes: {classes}")
    print(f"Latent dim: {args.latent_dim}  |  AE epochs: {args.ae_epochs}  |  "
          f"VAE epochs: {args.vae_epochs}")

    # ---- Load data ----
    all_datasets = load_all_class_datasets(
        args.data_dir, class_names=classes, batch_size=args.batch_size
    )

    # ---- Per-class pipeline ----
    summary: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        run_class_pipeline(cls, all_datasets[cls], args, summary)

    # ---- Final summary ----
    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)
    df = build_summary_table(summary)
    print(df.round(5).to_string())
    plot_summary_bar_chart(
        df,
        save_path=ASSETS_DIR / "summary_bar_chart.png" if args.save_plots else None,
    )


if __name__ == "__main__":
    main()
