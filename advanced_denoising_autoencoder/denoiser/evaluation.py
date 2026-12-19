"""Quantitative and qualitative evaluation of a trained denoiser."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import make_fixed_pairs
from .noise import NoiseConfig
from .utils import save_json
from .visualize import plot_noise_sweep, psnr_captions, save_comparison_grid, save_image_rows

# Noise levels swept to show how gracefully the model degrades.
SWEEP_LEVELS = {
    "gaussian": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    "salt_pepper": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
    "speckle": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
}
# One representative level per kind (used by the by-noise grid and compare.py).
REFERENCE_LEVEL = {"gaussian": 0.4, "salt_pepper": 0.2, "speckle": 0.4}


def per_image_metrics(clean: np.ndarray, other: np.ndarray, batch_size: int = 512):
    """Per-image PSNR (dB, capped at 100) and SSIM."""
    psnrs, ssims = [], []
    for i in range(0, len(clean), batch_size):
        c = tf.convert_to_tensor(clean[i : i + batch_size])
        o = tf.convert_to_tensor(np.clip(other[i : i + batch_size], 0.0, 1.0))
        psnrs.append(tf.image.psnr(c, o, max_val=1.0).numpy())
        ssims.append(tf.image.ssim(c, o, max_val=1.0).numpy())
    return np.minimum(np.concatenate(psnrs), 100.0), np.concatenate(ssims)


def denoise(model, noisy: np.ndarray, batch_size: int = 256) -> np.ndarray:
    return np.clip(model.predict(noisy, batch_size=batch_size, verbose=0), 0.0, 1.0)


def summarise(clean, noisy, denoised) -> dict:
    n_psnr, n_ssim = per_image_metrics(clean, noisy)
    d_psnr, d_ssim = per_image_metrics(clean, denoised)
    return {
        "noisy_psnr": float(n_psnr.mean()),
        "denoised_psnr": float(d_psnr.mean()),
        "psnr_gain": float(d_psnr.mean() - n_psnr.mean()),
        "noisy_ssim": float(n_ssim.mean()),
        "denoised_ssim": float(d_ssim.mean()),
        "ssim_gain": float(d_ssim.mean() - n_ssim.mean()),
    }


def evaluate_noise(model, clean, noise: NoiseConfig, seed=123, batch_size=256, keep_images=False):
    noisy, _ = make_fixed_pairs(clean, noise, seed)
    denoised = denoise(model, noisy, batch_size)
    result = {"noise": noise.to_dict(), "samples": int(len(clean)), **summarise(clean, noisy, denoised)}
    return (result, noisy, denoised) if keep_images else result


def noise_sweep(model, clean, kind: str, levels, seed=123, batch_size=256, max_samples=1000) -> dict:
    subset = clean[:max_samples]
    out = {"levels": list(levels), "noisy_psnr": [], "denoised_psnr": [], "noisy_ssim": [], "denoised_ssim": []}
    for level in levels:
        r = evaluate_noise(model, subset, NoiseConfig(kind, level, level), seed, batch_size)
        for key in ("noisy_psnr", "denoised_psnr", "noisy_ssim", "denoised_ssim"):
            out[key].append(r[key])
    return out


def _by_noise_grid(model, clean, out_path, seed, batch_size, n=8):
    """Same images under every noise kind: one noisy + one denoised row per kind."""
    subset = clean[:n]
    rows = [("Clean", subset)]
    for kind, level in REFERENCE_LEVEL.items():
        noisy, _ = make_fixed_pairs(subset, NoiseConfig(kind, level, level), seed)
        den = denoise(model, noisy, batch_size)
        label = kind.replace("_", " ")
        rows.append((f"{label}\nnoisy", noisy, {}, psnr_captions(subset, noisy)))
        rows.append((f"{label}\ndenoised", den, {}, psnr_captions(subset, den)))
    save_image_rows(rows, out_path, n=n, title="Same images, different noise types")


def render_markdown(results: dict, title: str) -> str:
    h = results["headline"]
    lines = [
        f"# {title}",
        "",
        f"Parameters: {results['params']:,}",
        "",
        f"## Headline ({h['noise']['kind']} noise {h['noise']['low']:g}-{h['noise']['high']:g}, "
        f"{h['samples']} test images)",
        "",
        "| Metric | Noisy input | Denoised | Gain |",
        "|---|---|---|---|",
        f"| PSNR (dB) | {h['noisy_psnr']:.2f} | {h['denoised_psnr']:.2f} | {h['psnr_gain']:+.2f} |",
        f"| SSIM | {h['noisy_ssim']:.4f} | {h['denoised_ssim']:.4f} | {h['ssim_gain']:+.4f} |",
        "",
        "## Noise-level sweeps",
    ]
    for kind, s in results["sweeps"].items():
        lines += [
            "",
            f"### {kind.replace('_', ' ')}",
            "",
            "| Level | Noisy PSNR | Denoised PSNR | Noisy SSIM | Denoised SSIM |",
            "|---|---|---|---|---|",
        ]
        for i, lvl in enumerate(s["levels"]):
            lines.append(
                f"| {lvl:g} | {s['noisy_psnr'][i]:.2f} | {s['denoised_psnr'][i]:.2f} "
                f"| {s['noisy_ssim'][i]:.4f} | {s['denoised_ssim'][i]:.4f} |"
            )
    return "\n".join(lines) + "\n"


def evaluate_run(
    model,
    clean_test: np.ndarray,
    noise: NoiseConfig,
    out_dir,
    seed: int = 123,
    batch_size: int = 256,
    n_grid: int = 10,
    sweep_samples: int = 1000,
    title: str = "Denoiser evaluation",
) -> dict:
    """Run the full evaluation and write report.json/.md and the figures into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    headline, noisy, denoised = evaluate_noise(model, clean_test, noise, seed, batch_size, keep_images=True)
    save_comparison_grid(clean_test, noisy, denoised, out_dir / "comparison.png", n=n_grid, title=noise.label)
    _by_noise_grid(model, clean_test, out_dir / "comparison_by_noise.png", seed, batch_size)

    sweeps = {
        kind: noise_sweep(model, clean_test, kind, levels, seed, batch_size, sweep_samples)
        for kind, levels in SWEEP_LEVELS.items()
    }
    plot_noise_sweep(sweeps, out_dir / "noise_sweep.png", title="Quality vs noise level")

    results = {"headline": headline, "sweeps": sweeps, "params": int(model.count_params())}
    save_json(results, out_dir / "report.json")
    (out_dir / "report.md").write_text(render_markdown(results, title))
    return results
