"""Training losses and image-quality metrics (all per-image, images in [0, 1])."""
from __future__ import annotations

import tensorflow as tf

SSIM_WEIGHT = 0.84  # weight of the SSIM term in the "mix" loss (Zhao et al., 2017)


def ssim_loss(y_true, y_pred):
    """1 - SSIM: optimises structural similarity instead of raw pixel error."""
    return 1.0 - tf.image.ssim(y_true, y_pred, max_val=1.0)


def l1_loss(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred), axis=[1, 2, 3])


def mix_loss(y_true, y_pred):
    """SSIM + L1 blend: sharp structure from SSIM, stable colour/brightness from L1."""
    return SSIM_WEIGHT * ssim_loss(y_true, y_pred) + (1.0 - SSIM_WEIGHT) * l1_loss(y_true, y_pred)


def get_loss(name: str):
    losses = {"mse": "mse", "mae": "mae", "ssim": ssim_loss, "mix": mix_loss}
    if name not in losses:
        raise ValueError(f"Unknown loss {name!r}; choose from {tuple(losses)}")
    return losses[name]


# Keras reports metrics under the function name -> "psnr" / "ssim" (+ "val_" prefix).
def psnr(y_true, y_pred):
    """Peak signal-to-noise ratio in dB, capped at 100 for (near-)identical images."""
    value = tf.image.psnr(y_true, tf.clip_by_value(y_pred, 0.0, 1.0), max_val=1.0)
    return tf.minimum(value, 100.0)


def ssim(y_true, y_pred):
    return tf.image.ssim(y_true, tf.clip_by_value(y_pred, 0.0, 1.0), max_val=1.0)
