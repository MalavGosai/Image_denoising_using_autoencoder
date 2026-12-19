"""Training callbacks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tensorflow import keras

from .visualize import save_comparison_grid


class SampleGridCallback(keras.callbacks.Callback):
    """Saves a clean/noisy/denoised grid of fixed validation images so you can
    watch the reconstruction improve (``samples/epoch_001.png``, ...)."""

    def __init__(self, noisy: np.ndarray, clean: np.ndarray, out_dir: Path, every: int = 5):
        super().__init__()
        self.noisy, self.clean, self.out_dir, self.every = noisy, clean, Path(out_dir), every

    def on_epoch_end(self, epoch, logs=None):
        if epoch != 0 and (epoch + 1) % self.every != 0:
            return
        pred = np.clip(self.model.predict(self.noisy, verbose=0), 0.0, 1.0)
        save_comparison_grid(
            self.clean,
            self.noisy,
            pred,
            self.out_dir / f"epoch_{epoch + 1:03d}.png",
            n=len(self.clean),
            title=f"Epoch {epoch + 1}",
        )


def build_callbacks(
    run_dir: Path,
    sample_noisy: np.ndarray,
    sample_clean: np.ndarray,
    patience: int = 6,
    lr_patience: int = 3,
    sample_every: int = 5,
    tensorboard: bool = False,
) -> list:
    run_dir = Path(run_dir)
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"), monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=lr_patience, min_lr=1e-6),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]
    if sample_every > 0:
        callbacks.append(SampleGridCallback(sample_noisy, sample_clean, run_dir / "samples", sample_every))
    if tensorboard:
        callbacks.append(keras.callbacks.TensorBoard(str(run_dir / "tensorboard")))
    return callbacks
