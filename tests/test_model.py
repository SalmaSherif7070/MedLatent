"""Unit tests for the model-building functions in ``src.model``.

Tests verify output shapes, forward-pass correctness, and loss computation
without requiring any dataset on disk.
"""

import unittest
from typing import Tuple

import numpy as np
import tensorflow as tf

from src.config import CHANNELS, IMG_SIZE
from src.model import (
    Sampling,
    build_autoencoder,
    build_decoder,
    build_encoder,
    build_vae_decoder,
    build_vae_encoder,
    vae_loss,
)


class TestEncoder(unittest.TestCase):
    """Tests for :func:`src.model.build_encoder`."""

    def test_output_shape(self) -> None:
        """Encoder output shape should be (batch, latent_dim)."""
        latent_dim: int = 2
        encoder = build_encoder(latent_dim)
        dummy_input = np.random.rand(4, IMG_SIZE, IMG_SIZE, CHANNELS).astype(
            "float32"
        )
        output = encoder.predict(dummy_input, verbose=0)
        self.assertEqual(output.shape, (4, latent_dim))

    def test_different_latent_dims(self) -> None:
        """Encoder should work with various latent dimensions."""
        for dim in [2, 8, 32]:
            encoder = build_encoder(dim)
            dummy = np.random.rand(2, IMG_SIZE, IMG_SIZE, CHANNELS).astype(
                "float32"
            )
            output = encoder.predict(dummy, verbose=0)
            self.assertEqual(output.shape, (2, dim))


class TestDecoder(unittest.TestCase):
    """Tests for :func:`src.model.build_decoder`."""

    def test_output_shape(self) -> None:
        """Decoder output shape should be (batch, IMG_SIZE, IMG_SIZE, CHANNELS)."""
        latent_dim: int = 2
        decoder = build_decoder(latent_dim)
        dummy_z = np.random.rand(4, latent_dim).astype("float32")
        output = decoder.predict(dummy_z, verbose=0)
        self.assertEqual(output.shape, (4, IMG_SIZE, IMG_SIZE, CHANNELS))

    def test_output_range(self) -> None:
        """Decoder output should be in [0, 1] due to sigmoid activation."""
        decoder = build_decoder(2)
        dummy_z = np.random.randn(8, 2).astype("float32")
        output = decoder.predict(dummy_z, verbose=0)
        self.assertTrue(np.all(output >= 0.0))
        self.assertTrue(np.all(output <= 1.0))


class TestAutoencoder(unittest.TestCase):
    """Tests for :func:`src.model.build_autoencoder`."""

    def test_end_to_end_shape(self) -> None:
        """Autoencoder output shape should match input shape."""
        ae, encoder, decoder = build_autoencoder(2)
        dummy = np.random.rand(4, IMG_SIZE, IMG_SIZE, CHANNELS).astype(
            "float32"
        )
        output = ae.predict(dummy, verbose=0)
        self.assertEqual(output.shape, dummy.shape)

    def test_returns_three_models(self) -> None:
        """build_autoencoder should return (ae, encoder, decoder)."""
        result = build_autoencoder(2)
        self.assertEqual(len(result), 3)
        for model in result:
            self.assertIsInstance(model, tf.keras.Model)

    def test_is_compiled(self) -> None:
        """The autoencoder should be compiled (has an optimizer)."""
        ae, _, _ = build_autoencoder(2)
        self.assertIsNotNone(ae.optimizer)


class TestSampling(unittest.TestCase):
    """Tests for the :class:`src.model.Sampling` layer."""

    def test_output_shape(self) -> None:
        """Sampling layer should preserve shape of mean input."""
        sampling = Sampling()
        mean = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        log_var = tf.constant([[0.0, 0.0], [0.0, 0.0]])
        z = sampling([mean, log_var])
        self.assertEqual(z.shape, (2, 2))

    def test_deterministic_with_zero_variance(self) -> None:
        """With log_var → -inf, z should approximate mean."""
        sampling = Sampling()
        mean = tf.constant([[5.0, 10.0]])
        log_var = tf.constant([[-100.0, -100.0]])  # exp(-50) ≈ 0
        z = sampling([mean, log_var])
        np.testing.assert_array_almost_equal(z.numpy(), mean.numpy(), decimal=3)


class TestVAEEncoder(unittest.TestCase):
    """Tests for :func:`src.model.build_vae_encoder`."""

    def test_output_count_and_shapes(self) -> None:
        """VAE encoder should return three tensors: mean, log_var, z."""
        vae_enc = build_vae_encoder(2)
        dummy = np.random.rand(4, IMG_SIZE, IMG_SIZE, CHANNELS).astype(
            "float32"
        )
        outputs = vae_enc.predict(dummy, verbose=0)
        self.assertEqual(len(outputs), 3)
        for out in outputs:
            self.assertEqual(out.shape, (4, 2))


class TestVAEDecoder(unittest.TestCase):
    """Tests for :func:`src.model.build_vae_decoder`."""

    def test_output_shape(self) -> None:
        """VAE decoder output should be (batch, IMG_SIZE, IMG_SIZE, CHANNELS)."""
        vae_dec = build_vae_decoder(2)
        dummy_z = np.random.rand(4, 2).astype("float32")
        output = vae_dec.predict(dummy_z, verbose=0)
        self.assertEqual(output.shape, (4, IMG_SIZE, IMG_SIZE, CHANNELS))


class TestVAELoss(unittest.TestCase):
    """Tests for :func:`src.model.vae_loss`."""

    def test_returns_three_tensors(self) -> None:
        """vae_loss should return (total, recon, kl)."""
        x = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        x_recon = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        mean = tf.zeros((4, 2))
        log_var = tf.zeros((4, 2))
        total, recon, kl = vae_loss(x, x_recon, mean, log_var)
        self.assertEqual(total.shape, ())
        self.assertEqual(recon.shape, ())
        self.assertEqual(kl.shape, ())

    def test_kl_zero_for_standard_normal(self) -> None:
        """KL divergence should be zero when mean=0, log_var=0."""
        x = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        mean = tf.zeros((4, 2))
        log_var = tf.zeros((4, 2))
        _, _, kl = vae_loss(x, x, mean, log_var)
        # KL(N(0,1) || N(0,1)) = 0
        self.assertAlmostEqual(kl.numpy(), 0.0, places=4)

    def test_total_equals_sum(self) -> None:
        """Total loss should equal recon + kl."""
        x = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        x_recon = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        mean = tf.random.normal((4, 2))
        log_var = tf.random.normal((4, 2))
        total, recon, kl = vae_loss(x, x_recon, mean, log_var)
        np.testing.assert_almost_equal(
            total.numpy(), recon.numpy() + kl.numpy(), decimal=4
        )


if __name__ == "__main__":
    unittest.main()
