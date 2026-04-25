"""Unit tests for visualisation utility functions in ``src.visualization``.

These tests verify return shapes and types of the non-plotting helpers.
Actual plot rendering is not tested (it would require a display backend).
"""

import unittest

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model

from src.config import CHANNELS, IMG_SIZE
from src.model import build_decoder, build_encoder, build_vae_encoder
from src.visualization import generate_samples, get_latent_codes


class TestGenerateSamples(unittest.TestCase):
    """Tests for :func:`src.visualization.generate_samples`."""

    def test_output_shape(self) -> None:
        """Generated samples should have shape (n, IMG_SIZE, IMG_SIZE, CHANNELS)."""
        decoder: Model = build_decoder(2)
        samples: np.ndarray = generate_samples(decoder, latent_dim=2, n=8)
        self.assertEqual(samples.shape, (8, IMG_SIZE, IMG_SIZE, CHANNELS))

    def test_output_range(self) -> None:
        """Generated samples should be in [0, 1] (sigmoid output)."""
        decoder: Model = build_decoder(2)
        samples: np.ndarray = generate_samples(decoder, latent_dim=2, n=4)
        self.assertTrue(np.all(samples >= 0.0))
        self.assertTrue(np.all(samples <= 1.0))


class TestGetLatentCodes(unittest.TestCase):
    """Tests for :func:`src.visualization.get_latent_codes`."""

    @classmethod
    def _make_dummy_dataset(cls, n_batches: int = 3, batch_size: int = 4) -> tf.data.Dataset:
        """Create a synthetic dataset of random images."""
        images = np.random.rand(
            n_batches * batch_size, IMG_SIZE, IMG_SIZE, CHANNELS
        ).astype("float32")
        return tf.data.Dataset.from_tensor_slices(images).batch(batch_size)

    def test_ae_latent_shape(self) -> None:
        """AE latent codes should have shape (N, latent_dim)."""
        encoder: Model = build_encoder(2)
        ds = self._make_dummy_dataset(n_batches=2, batch_size=4)
        codes: np.ndarray = get_latent_codes(encoder, ds, is_vae=False, max_batches=2)
        self.assertEqual(codes.shape, (8, 2))

    def test_vae_latent_shape(self) -> None:
        """VAE latent codes (mean) should have shape (N, latent_dim)."""
        vae_enc: Model = build_vae_encoder(2)
        ds = self._make_dummy_dataset(n_batches=2, batch_size=4)
        codes: np.ndarray = get_latent_codes(vae_enc, ds, is_vae=True, max_batches=2)
        self.assertEqual(codes.shape, (8, 2))

    def test_max_batches_limit(self) -> None:
        """Should not exceed max_batches worth of data."""
        encoder: Model = build_encoder(2)
        ds = self._make_dummy_dataset(n_batches=5, batch_size=4)
        codes: np.ndarray = get_latent_codes(encoder, ds, is_vae=False, max_batches=2)
        self.assertEqual(codes.shape[0], 8)  # 2 batches × 4


if __name__ == "__main__":
    unittest.main()
