"""Autoencoder and Variational Autoencoder model builders.

This module defines the convolutional encoder/decoder architectures used
throughout the MedLatent project.  Both the standard AE and the VAE share
the same convolutional backbone; the only difference is the probabilistic
bottleneck of the VAE (mean, log-variance, and the reparameterisation
trick).

Architecture overview
---------------------
- **Encoder**: ``64×64×1 → Conv(32) → Conv(64) → Conv(128) → Flatten → Dense(LATENT_DIM)``
- **Decoder**: ``LATENT_DIM → Dense(8*8*128) → Reshape → ConvT(64) → ConvT(32) → ConvT(1)``

Typical usage::

    from src.model import build_autoencoder, build_vae_encoder, build_vae_decoder

    ae, encoder, decoder = build_autoencoder(latent_dim=2)
    vae_enc = build_vae_encoder(latent_dim=2)
    vae_dec = build_vae_decoder(latent_dim=2)
"""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import Model, layers, losses, optimizers

from src.config import CHANNELS, IMG_SIZE


# ---------------------------------------------------------------------------
# Standard Autoencoder
# ---------------------------------------------------------------------------


def build_encoder(latent_dim: int) -> Model:
    """Build a convolutional encoder that maps images to a latent vector.

    Args:
        latent_dim: Dimensionality of the latent representation.

    Returns:
        A ``tf.keras.Model`` with input shape ``(IMG_SIZE, IMG_SIZE, CHANNELS)``
        and output shape ``(latent_dim,)``.
    """
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS))
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    z = layers.Dense(latent_dim)(x)
    return Model(inputs, z, name="encoder")


def build_decoder(latent_dim: int) -> Model:
    """Build a convolutional decoder that maps a latent vector to an image.

    Args:
        latent_dim: Dimensionality of the latent representation.

    Returns:
        A ``tf.keras.Model`` with input shape ``(latent_dim,)`` and output
        shape ``(IMG_SIZE, IMG_SIZE, CHANNELS)``.
    """
    inputs = layers.Input(shape=(latent_dim,))
    x = layers.Dense(8 * 8 * 128, activation="relu")(inputs)
    x = layers.Reshape((8, 8, 128))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(x)
    return Model(inputs, x, name="decoder")


def build_autoencoder(
    latent_dim: int,
) -> Tuple[Model, Model, Model]:
    """Build and compile a standard convolutional autoencoder.

    The autoencoder is compiled with Adam (lr=1e-3) and MSE loss.

    Args:
        latent_dim: Dimensionality of the latent representation.

    Returns:
        A three-tuple ``(autoencoder, encoder, decoder)`` of Keras models.
    """
    encoder: Model = build_encoder(latent_dim)
    decoder: Model = build_decoder(latent_dim)
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS))
    ae = Model(inputs, decoder(encoder(inputs)), name="autoencoder")
    ae.compile(optimizer=optimizers.Adam(1e-3), loss=losses.MeanSquaredError())
    return ae, encoder, decoder


# ---------------------------------------------------------------------------
# Variational Autoencoder
# ---------------------------------------------------------------------------


class Sampling(layers.Layer):
    """Reparameterisation-trick sampling layer.

    Given ``(mean, log_var)`` the layer samples::

        z = mean + exp(0.5 * log_var) * epsilon

    where ``epsilon ~ N(0, I)``.
    """

    def call(self, inputs: Tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        """Forward pass: sample from the approximate posterior.

        Args:
            inputs: A two-element tuple ``(mean, log_var)`` where each
                tensor has shape ``(batch, latent_dim)``.

        Returns:
            Sampled latent vector with the same shape as *mean*.
        """
        mean, log_var = inputs
        return mean + tf.exp(0.5 * log_var) * tf.random.normal(tf.shape(mean))


def build_vae_encoder(latent_dim: int) -> Model:
    """Build a VAE encoder that outputs ``(mean, log_var, z)``.

    The encoder shares the same convolutional backbone as the standard AE
    encoder but produces two heads (``mean`` and ``log_var``) and a sampled
    latent code ``z`` via the :class:`Sampling` layer.

    Args:
        latent_dim: Dimensionality of the latent representation.

    Returns:
        A ``tf.keras.Model`` with input shape ``(IMG_SIZE, IMG_SIZE, CHANNELS)``
        and three outputs: ``mean``, ``log_var``, and ``z``.
    """
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, CHANNELS))
    x = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu")(inputs)
    x = layers.Conv2D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    mean = layers.Dense(latent_dim, name="mean")(x)
    log_var = layers.Dense(latent_dim, name="log_var")(x)
    z = Sampling()([mean, log_var])
    return Model(inputs, [mean, log_var, z], name="vae_encoder")


def build_vae_decoder(latent_dim: int) -> Model:
    """Build a VAE decoder (identical architecture to the standard decoder).

    Args:
        latent_dim: Dimensionality of the latent representation.

    Returns:
        A ``tf.keras.Model`` with input shape ``(latent_dim,)`` and output
        shape ``(IMG_SIZE, IMG_SIZE, CHANNELS)``.
    """
    inputs = layers.Input(shape=(latent_dim,))
    x = layers.Dense(8 * 8 * 128, activation="relu")(inputs)
    x = layers.Reshape((8, 8, 128))(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(x)
    return Model(inputs, x, name="vae_decoder")


def vae_loss(
    x: tf.Tensor,
    x_recon: tf.Tensor,
    mean: tf.Tensor,
    log_var: tf.Tensor,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Compute the VAE evidence lower-bound (ELBO) loss.

    The loss is the sum of:

    - **Reconstruction loss**: pixel-wise binary cross-entropy, summed over
      spatial dimensions and averaged over the batch.
    - **KL divergence**: ``-0.5 * Σ(1 + log_var - mean² - exp(log_var))``,
      summed over the latent dimensions and averaged over the batch.

    Args:
        x:       Original images, shape ``(B, H, W, C)``.
        x_recon: Reconstructed images, same shape.
        mean:    Encoder mean output, shape ``(B, latent_dim)``.
        log_var: Encoder log-variance output, shape ``(B, latent_dim)``.

    Returns:
        A three-tuple ``(total_loss, reconstruction_loss, kl_loss)``.
    """
    recon: tf.Tensor = tf.reduce_mean(
        tf.reduce_sum(losses.binary_crossentropy(x, x_recon), axis=[1, 2])
    )
    kl: tf.Tensor = -0.5 * tf.reduce_mean(
        tf.reduce_sum(
            1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1
        )
    )
    return recon + kl, recon, kl
