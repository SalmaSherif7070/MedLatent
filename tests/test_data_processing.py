"""Unit tests for data processing functions in ``src.data_processing``.

These tests use synthetic data so they run without the Medical MNIST
dataset on disk.
"""

import pathlib
import tempfile
import unittest
from typing import Optional

import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import CHANNELS, IMG_SIZE
from src.data_processing import add_noise, build_class_dataset, load_and_preprocess


class TestLoadAndPreprocess(unittest.TestCase):
    """Tests for :func:`src.data_processing.load_and_preprocess`."""

    _tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    _img_path: Optional[str] = None

    @classmethod
    def setUpClass(cls) -> None:
        """Create a temporary JPEG image for testing."""
        cls._tmp_dir = tempfile.TemporaryDirectory()
        img_array = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        img = Image.fromarray(img_array, mode="L")
        cls._img_path = str(pathlib.Path(cls._tmp_dir.name) / "test.jpeg")
        img.save(cls._img_path)

    @classmethod
    def tearDownClass(cls) -> None:
        """Clean up temporary directory."""
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()

    def test_output_shape(self) -> None:
        """Loaded image should have shape (IMG_SIZE, IMG_SIZE, CHANNELS)."""
        result = load_and_preprocess(tf.constant(self._img_path))
        self.assertEqual(result.shape, (IMG_SIZE, IMG_SIZE, CHANNELS))

    def test_output_dtype(self) -> None:
        """Loaded image should be float32."""
        result = load_and_preprocess(tf.constant(self._img_path))
        self.assertEqual(result.dtype, tf.float32)

    def test_output_range(self) -> None:
        """Pixel values should be normalised to [0, 1]."""
        result = load_and_preprocess(tf.constant(self._img_path))
        self.assertGreaterEqual(float(tf.reduce_min(result)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(result)), 1.0)


class TestBuildClassDataset(unittest.TestCase):
    """Tests for :func:`src.data_processing.build_class_dataset`."""

    _tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    _data_dir: Optional[str] = None

    @classmethod
    def setUpClass(cls) -> None:
        """Create a temporary directory with a fake class folder of images."""
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._data_dir = cls._tmp_dir.name
        class_dir = pathlib.Path(cls._data_dir) / "FakeClass"
        class_dir.mkdir()
        for i in range(10):
            img_array = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
            img = Image.fromarray(img_array, mode="L")
            img.save(class_dir / f"img_{i:03d}.jpeg")

    @classmethod
    def tearDownClass(cls) -> None:
        """Clean up temporary directory."""
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()

    def test_returns_dataset(self) -> None:
        """build_class_dataset should return a tf.data.Dataset."""
        ds = build_class_dataset(self._data_dir, "FakeClass", batch_size=4)
        self.assertIsInstance(ds, tf.data.Dataset)

    def test_batch_shape(self) -> None:
        """Batches should have the expected spatial dimensions."""
        ds = build_class_dataset(self._data_dir, "FakeClass", batch_size=4)
        for batch in ds.take(1):
            self.assertEqual(batch.shape[1:], (IMG_SIZE, IMG_SIZE, CHANNELS))
            self.assertLessEqual(batch.shape[0], 4)

    def test_raises_on_missing_class(self) -> None:
        """Should raise ValueError if the class folder has no images."""
        with self.assertRaises(ValueError):
            build_class_dataset(self._data_dir, "NonExistentClass")


class TestAddNoise(unittest.TestCase):
    """Tests for :func:`src.data_processing.add_noise`."""

    def test_output_shape(self) -> None:
        """Noisy images should have the same shape as input."""
        images = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        noisy = add_noise(images)
        self.assertEqual(noisy.shape, images.shape)

    def test_output_range(self) -> None:
        """Noisy images should be clipped to [0, 1]."""
        images = tf.random.uniform((4, IMG_SIZE, IMG_SIZE, CHANNELS))
        noisy = add_noise(images, factor=0.5)
        self.assertGreaterEqual(float(tf.reduce_min(noisy)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(noisy)), 1.0)

    def test_noise_is_added(self) -> None:
        """Output should differ from input (with high probability)."""
        images = tf.constant(
            np.full((4, IMG_SIZE, IMG_SIZE, CHANNELS), 0.5, dtype="float32")
        )
        noisy = add_noise(images, factor=0.3)
        # With factor=0.3 on a constant image, the result should differ
        self.assertFalse(
            np.allclose(images.numpy(), noisy.numpy()),
            "Noisy images should not be identical to the original.",
        )

    def test_zero_noise(self) -> None:
        """With factor=0, output should equal input."""
        images = tf.random.uniform((2, IMG_SIZE, IMG_SIZE, CHANNELS))
        noisy = add_noise(images, factor=0.0)
        np.testing.assert_array_almost_equal(
            images.numpy(), noisy.numpy(), decimal=5
        )


if __name__ == "__main__":
    unittest.main()
