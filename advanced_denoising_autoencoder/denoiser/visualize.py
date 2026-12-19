"""Matplotlib figures (headless-safe)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GRAY = "#8a8f98"  # noisy input / baseline
# Categorical slots 1-3 of a colour-blind-validated palette (blue, orange, aqua).
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
BLUE = PALETTE[0]


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _show(ax, img, **kw):
    if img.shape[-1] == 1:
        kw.setdefault("cmap", "gray")
        kw.setdefault("vmin", 0)
        kw.setdefault("vmax", 1)
        ax.imshow(img[..., 0], **kw)
    else:
        ax.imshow(np.clip(img, 0, 1))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def psnr_captions(clean: np.ndarray, other: np.ndarray) -> list[str]:
    mse = np.mean((clean - np.clip(other, 0, 1)) ** 2, axis=(1, 2, 3))
    values = 10 * np.log10(1.0 / np.maximum(mse, 1e-10))
    return [f"{v:.1f} dB" for v in values]


def save_image_rows(rows, path, n: int = 8, title: str | None = None) -> None:
    """Grid with one labelled row per entry.

    ``rows`` is a list of ``(label, images[, imshow_kwargs[, captions]])`` tuples.
    """
    n = min(n, len(rows[0][1]))
    fig, axes = plt.subplots(
        len(rows), n, figsize=(1.45 * n + 0.9, 1.55 * len(rows) + 0.5), squeeze=False
    )
    for r, row in enumerate(rows):
        label, imgs = row[0], row[1]
        kw = row[2] if len(row) > 2 else {}
        captions = row[3] if len(row) > 3 else None
        for i in range(n):
            _show(axes[r, i], imgs[i], **kw)
            if captions:
                axes[r, i].set_title(captions[i], fontsize=7, pad=2)
        axes[r, 0].set_ylabel(label, fontsize=10)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_comparison_grid(clean, noisy, denoised, path, n: int = 10, title: str | None = None) -> None:
    """Clean / noisy / denoised rows (with per-image PSNR) plus an absolute-error heat map."""
    n = min(n, len(clean))
    c, y, d = clean[:n], noisy[:n], denoised[:n]
    error = np.abs(d - c).mean(axis=-1, keepdims=True)
    rows = [
        ("Clean", c),
        ("Noisy", y, {}, psnr_captions(c, y)),
        ("Denoised", d, {}, psnr_captions(c, d)),
        ("|Error|", error, {"cmap": "magma", "vmin": 0, "vmax": 0.5}),
    ]
    save_image_rows(rows, path, n, title)


def plot_training_curves(history: dict, path) -> None:
    panels = [(k, label) for k, label in (("loss", "Loss"), ("psnr", "PSNR (dB)"), ("ssim", "SSIM")) if k in history]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    for ax, (key, label) in zip(axes[0], panels):
        epochs = np.arange(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], color=GRAY, label="train")
        if f"val_{key}" in history:
            ax.plot(epochs, history[f"val_{key}"], color=BLUE, label="validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        _style(ax)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_noise_sweep(sweeps: dict, path, title: str | None = None) -> None:
    """PSNR / SSIM of noisy vs denoised images as the noise level increases."""
    kinds = list(sweeps)
    xlabels = {"gaussian": "noise sigma", "speckle": "noise sigma", "salt_pepper": "corrupted pixel fraction"}
    fig, axes = plt.subplots(2, len(kinds), figsize=(4.2 * len(kinds), 6.2), squeeze=False)
    for j, kind in enumerate(kinds):
        s = sweeps[kind]
        for i, (metric, label) in enumerate((("psnr", "PSNR (dB)"), ("ssim", "SSIM"))):
            ax = axes[i, j]
            ax.plot(s["levels"], s[f"noisy_{metric}"], "o--", color=GRAY, label="noisy input")
            ax.plot(s["levels"], s[f"denoised_{metric}"], "o-", color=BLUE, label="denoised")
            ax.set_xlabel(xlabels.get(kind, "level"))
            ax.set_ylabel(label)
            _style(ax)
            if i == 0:
                ax.set_title(kind.replace("_", " "))
            if i == 0 and j == 0:
                ax.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_model_comparison(baseline: dict, models: dict, path) -> None:
    """Grouped bars of PSNR per noise kind: noisy baseline followed by each model."""
    kinds, names = list(baseline), list(models)
    width = 0.8 / (len(names) + 1)
    x = np.arange(len(kinds))
    fig, ax = plt.subplots(figsize=(2.2 * len(kinds) + 1.5 * len(names), 4.2))
    ax.bar(x - 0.4 + width / 2, [baseline[k]["psnr"] for k in kinds], width, color=GRAY, label="noisy input")
    for j, name in enumerate(names):
        ax.bar(
            x - 0.4 + width * (j + 1.5),
            [models[name][k]["psnr"] for k in kinds],
            width,
            color=PALETTE[j % len(PALETTE)],
            label=name,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", " ") for k in kinds])
    ax.set_ylabel("PSNR (dB)")
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_side_by_side(panels: list[tuple[str, np.ndarray]], path) -> None:
    """Titled single-row figure of arbitrary-size images (used by denoise_image.py)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5), squeeze=False)
    for ax, (title, img) in zip(axes[0], panels):
        _show(ax, img)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(Path(path), dpi=130)
    plt.close(fig)
