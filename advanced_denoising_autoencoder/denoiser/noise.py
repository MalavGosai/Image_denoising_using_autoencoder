"""Noise models used to corrupt clean images (vectorised TensorFlow ops).

Every function takes a batch ``x`` of shape (B, H, W, C) with values in [0, 1].
The noise *level* is drawn per image from ``[low, high]`` so one model can learn
*blind* denoising; set ``low == high`` for a fixed level.

Level semantics
    gaussian     standard deviation of additive N(0, level^2) noise
    speckle      standard deviation of multiplicative noise  x * (1 + N(0, level^2))
    salt_pepper  fraction of pixels replaced by pure black or pure white
    mixed        each image gets a random one of the three kinds above
                 (salt_pepper uses level / 2 so it stays comparable)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import tensorflow as tf

NOISE_KINDS = ("gaussian", "salt_pepper", "speckle", "mixed")

# Sensible default (low, high) range per kind.
DEFAULT_RANGES = {
    "gaussian": (0.1, 0.5),
    "salt_pepper": (0.05, 0.3),
    "speckle": (0.1, 0.5),
    "mixed": (0.1, 0.5),
}


@dataclass(frozen=True)
class NoiseConfig:
    kind: str = "gaussian"
    low: float = 0.1
    high: float = 0.5

    def __post_init__(self):
        if self.kind not in NOISE_KINDS:
            raise ValueError(f"Unknown noise kind {self.kind!r}; choose from {NOISE_KINDS}")
        if not 0.0 <= self.low <= self.high:
            raise ValueError(f"Need 0 <= low <= high, got low={self.low}, high={self.high}")

    @classmethod
    def from_args(cls, kind: str, low: float | None = None, high: float | None = None) -> "NoiseConfig":
        d_lo, d_hi = DEFAULT_RANGES[kind]
        if low is None and high is None:
            low, high = d_lo, d_hi
        elif low is None:
            low = min(d_lo, high)
        elif high is None:
            high = max(d_hi, low)
        return cls(kind, float(low), float(high))

    @property
    def label(self) -> str:
        if self.low == self.high:
            return f"{self.kind} {self.low:g}"
        return f"{self.kind} {self.low:g}-{self.high:g}"

    def to_dict(self) -> dict:
        return asdict(self)


def _levels(batch, cfg: NoiseConfig):
    shape = tf.stack([batch, 1, 1, 1])
    if cfg.low == cfg.high:
        return tf.fill(shape, tf.constant(cfg.low, tf.float32))
    return tf.random.uniform(shape, cfg.low, cfg.high)


def _gaussian(x, level):
    return x + level * tf.random.normal(tf.shape(x))


def _speckle(x, level):
    return x + x * level * tf.random.normal(tf.shape(x))


def _salt_pepper(x, amount):
    # One random draw per *pixel* (shared across channels) so colour pixels turn fully black/white.
    pixel_shape = tf.concat([tf.shape(x)[:3], [1]], axis=0)
    r = tf.random.uniform(pixel_shape)
    out = tf.where(r < amount / 2.0, 0.0, x)
    return tf.where(r > 1.0 - amount / 2.0, 1.0, out)


def add_noise(x, cfg: NoiseConfig):
    """Corrupt a batch of clean images and clip back to [0, 1]."""
    x = tf.convert_to_tensor(x, tf.float32)
    batch = tf.shape(x)[0]
    level = _levels(batch, cfg)

    if cfg.kind == "gaussian":
        out = _gaussian(x, level)
    elif cfg.kind == "speckle":
        out = _speckle(x, level)
    elif cfg.kind == "salt_pepper":
        out = _salt_pepper(x, level)
    else:  # mixed: a random kind per image
        pick = tf.random.uniform(tf.stack([batch, 1, 1, 1]), minval=0, maxval=3, dtype=tf.int32)
        out = tf.where(
            pick == 0,
            _gaussian(x, level),
            tf.where(pick == 1, _salt_pepper(x, level * 0.5), _speckle(x, level)),
        )
    return tf.clip_by_value(out, 0.0, 1.0)
