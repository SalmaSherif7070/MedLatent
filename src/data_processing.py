"""Data loading and preprocessing pipeline for Medical MNIST.

This module provides functions to read medical images from disk, normalise
them to ``[0, 1]``, and wrap them in high-performance ``tf.data.Dataset``
pipelines suitable for training and evaluation.

Typical usage::

    from src.data_processing import load_all_class_datasets

    datasets = load_all_class_datasets("data/raw")
    abdomen_train = datasets["AbdomenCT"]["train"]
"""

import pathlib
from typing import Optional, Union

import tensorflow as tf

from src.config import BATCH_SIZE, CHANNELS, CLASS_NAMES, IMG_SIZE, NOISE_FACTOR


# ---------------------------------------------------------------------------
# Single-image loading
# ---------------------------------------------------------------------------


def load_and_preprocess(path: tf.Tensor) -> tf.Tensor:
    """Read an image file from *path*, resize, and normalise to ``[0, 1]``.

    Args:
        path: A scalar ``tf.string`` tensor containing the file path.

    Returns:
        A ``tf.float32`` tensor of shape ``(IMG_SIZE, IMG_SIZE, CHANNELS)``.
    """
    raw: tf.Tensor = tf.io.read_file(path)
    image: tf.Tensor = tf.image.decode_image(
        raw, channels=CHANNELS, expand_animations=False
    )
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = tf.cast(image, tf.float32) / 255.0
    image.set_shape([IMG_SIZE, IMG_SIZE, CHANNELS])
    return image


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------


def build_class_dataset(
    data_dir: Union[str, pathlib.Path],
    class_name: str,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a ``tf.data.Dataset`` for a single anatomical class.

    The function scans *data_dir/class_name* for ``*.jpeg`` (falling back to
    ``*.jpg``) images and returns a batched, prefetched dataset of normalised
    tensors.  No labels are included — autoencoders are unsupervised.

    Args:
        data_dir:   Root directory containing one sub-folder per class.
        class_name: Name of the anatomical class (e.g. ``"AbdomenCT"``).
        batch_size: Number of images per mini-batch.
        shuffle:    Whether to shuffle the dataset.
        seed:       Random seed for the shuffle buffer.

    Returns:
        A ``tf.data.Dataset`` yielding batches of shape
        ``(batch_size, IMG_SIZE, IMG_SIZE, CHANNELS)``.

    Raises:
        ValueError: If no images are found in the class directory.
    """
    cls_dir: pathlib.Path = pathlib.Path(data_dir) / class_name
    paths: list[pathlib.Path] = sorted(cls_dir.glob("*.jpeg")) or sorted(
        cls_dir.glob("*.jpg")
    )
    if not paths:
        raise ValueError(f"No images found in {cls_dir}")

    path_ds: tf.data.Dataset = tf.data.Dataset.from_tensor_slices(
        tf.constant([str(p) for p in paths], dtype=tf.string)
    )
    image_ds: tf.data.Dataset = path_ds.map(
        load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE
    )
    if shuffle:
        image_ds = image_ds.shuffle(5_000, seed=seed)
    return image_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_all_class_datasets(
    data_dir: Union[str, pathlib.Path],
    class_names: Optional[list[str]] = None,
    batch_size: int = BATCH_SIZE,
) -> dict[str, dict[str, tf.data.Dataset]]:
    """Load train and test datasets for every anatomical class.

    Args:
        data_dir:    Root directory containing one sub-folder per class.
        class_names: List of class names to load.  Defaults to all six
                     classes defined in :pydata:`src.config.CLASS_NAMES`.
        batch_size:  Number of images per mini-batch.

    Returns:
        A nested dictionary of the form::

            {
                "AbdomenCT": {"train": <Dataset>, "test": <Dataset>},
                ...
            }
    """
    if class_names is None:
        class_names = CLASS_NAMES

    class_datasets: dict[str, dict[str, tf.data.Dataset]] = {}
    for cls in class_names:
        class_datasets[cls] = {
            "train": build_class_dataset(
                data_dir, cls, batch_size=batch_size, shuffle=True
            ),
            "test": build_class_dataset(
                data_dir, cls, batch_size=batch_size, shuffle=False
            ),
        }
        print(f"  {cls}: loaded")
    return class_datasets


# ---------------------------------------------------------------------------
# Noise augmentation
# ---------------------------------------------------------------------------


def add_noise(
    images: tf.Tensor, factor: float = NOISE_FACTOR
) -> tf.Tensor:
    """Add Gaussian noise to *images* and clip to ``[0, 1]``.

    Args:
        images: A batch of images with values in ``[0, 1]``.
        factor: Standard deviation of the additive Gaussian noise.

    Returns:
        Noisy images clipped to ``[0, 1]``, same shape as input.
    """
    return tf.clip_by_value(
        images + factor * tf.random.normal(tf.shape(images)), 0.0, 1.0
    )
