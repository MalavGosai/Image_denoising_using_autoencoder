"""Datasets and tf.data pipelines.

Training noise is generated *on the fly* inside the pipeline, so every epoch sees
a fresh corruption of every image (strong implicit regularisation). Validation and
test noise is generated once with a fixed seed so metrics are comparable across
epochs and across models.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .noise import NoiseConfig, add_noise

REAL_DATASETS = ("mnist", "fashion_mnist", "cifar10")
# Offline procedural datasets (used by the tests and for quick sanity runs).
SYNTHETIC_DATASETS = ("synthetic", "synthetic_gray")
DATASETS = REAL_DATASETS + SYNTHETIC_DATASETS


def _synthetic(n: int, seed: int, size: int, channels: int) -> np.ndarray:
    """Random circles/rectangles on a soft gradient background, float32 in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    images = np.zeros((n, size, size, channels), np.float32)
    for i in range(n):
        base = rng.uniform(0.0, 0.3, size=(channels,))
        img = np.ones((size, size, channels), np.float32) * base
        gradient = (xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1)) / size
        img += 0.15 * gradient[..., None]
        for _ in range(rng.integers(1, 4)):
            color = rng.uniform(0.3, 1.0, size=(channels,))
            if rng.random() < 0.5:
                cx, cy = rng.uniform(0.2, 0.8, 2) * size
                r = rng.uniform(0.1, 0.3) * size
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
            else:
                x0, y0 = rng.integers(0, size * 2 // 3, 2)
                w, h = rng.integers(size // 5, size // 2, 2)
                mask = (xx >= x0) & (xx < x0 + w) & (yy >= y0) & (yy < y0 + h)
            img[mask] = color
        images[i] = np.clip(img, 0.0, 1.0)
    return images


def get_splits(
    name: str,
    val_fraction: float = 0.1,
    seed: int = 42,
    limit_train: int | None = None,
    limit_test: int | None = None,
) -> dict[str, np.ndarray]:
    """Return ``{"train", "val", "test"}`` float32 arrays of shape (N, H, W, C) in [0, 1].

    Validation images are held out from the training set; the test set is only used
    for the final evaluation.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")

    if name in SYNTHETIC_DATASETS:
        size, channels = (32, 3) if name == "synthetic" else (28, 1)
        x_train = _synthetic(limit_train or 8000, seed, size, channels)
        x_test = _synthetic(limit_test or 1000, seed + 1, size, channels)
    else:
        (x_train, _), (x_test, _) = getattr(keras.datasets, name).load_data()
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0
        if x_train.ndim == 3:  # grayscale datasets come without a channel axis
            x_train, x_test = x_train[..., None], x_test[..., None]
        if limit_train:
            x_train = x_train[:limit_train]
        if limit_test:
            x_test = x_test[:limit_test]

    rng = np.random.default_rng(seed)
    x_train = x_train[rng.permutation(len(x_train))]
    n_val = max(1, int(len(x_train) * val_fraction))
    return {"train": x_train[n_val:], "val": x_train[:n_val], "test": x_test}


def make_train_dataset(
    clean: np.ndarray,
    noise: NoiseConfig,
    batch_size: int,
    seed: int = 42,
    augment: bool = False,
) -> tf.data.Dataset:
    """Shuffled ``(noisy, clean)`` batches with fresh noise every epoch."""
    ds = tf.data.Dataset.from_tensor_slices(clean)
    ds = ds.shuffle(min(len(clean), 20000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)

    def corrupt(batch):
        if augment:
            batch = tf.image.random_flip_left_right(batch)
        return add_noise(batch, noise), batch

    return ds.map(corrupt, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def make_fixed_pairs(
    clean: np.ndarray, noise: NoiseConfig, seed: int, chunk: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Corrupt ``clean`` once with a fixed seed. Returns ``(noisy, clean)`` as NumPy arrays."""
    tf.random.set_seed(seed)
    noisy = np.concatenate(
        [add_noise(clean[i : i + chunk], noise).numpy() for i in range(0, len(clean), chunk)]
    )
    return noisy, clean


def make_eval_dataset(noisy: np.ndarray, clean: np.ndarray, batch_size: int) -> tf.data.Dataset:
    return tf.data.Dataset.from_tensor_slices((noisy, clean)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
