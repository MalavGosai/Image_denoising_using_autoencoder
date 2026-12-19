#!/usr/bin/env python
"""Denoise your own image file with a trained run.

The trained model is rebuilt as a fully convolutional network, so images of any
size work (they are edge-padded to the needed multiple and cropped back).

Examples
    python denoise_image.py --run-dir runs/<run> --input photo.png
    python denoise_image.py --run-dir runs/<run> --input photo.png --add-noise gaussian --level 0.3

Note: a model only denoises what it was trained on. A model trained on MNIST will
not clean up holiday photos; train on ``--dataset cifar10`` for natural images.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import denoiser  # noqa: F401
import numpy as np
from PIL import Image

from denoiser.models import model_pad_multiple, pad_amounts, to_fully_convolutional
from denoiser.noise import NOISE_KINDS, NoiseConfig, add_noise
from denoiser.utils import load_run
from denoiser.visualize import save_side_by_side


def denoise_array(fc_model, img: np.ndarray, multiple: int) -> np.ndarray:
    """Denoise one (H, W, C) float image in [0, 1] with a fully convolutional model."""
    h, w = img.shape[:2]
    (top, bottom), (left, right) = pad_amounts(h, w, multiple)
    mode = "reflect" if min(h, w) > 1 else "edge"
    padded = np.pad(img, ((top, bottom), (left, right), (0, 0)), mode=mode)
    out = fc_model(padded[None], training=False).numpy()[0]
    return np.clip(out[top : top + h, left : left + w], 0.0, 1.0)


def to_uint8(img: np.ndarray) -> Image.Image:
    arr = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None, help="default: <input>_denoised.png")
    p.add_argument("--add-noise", choices=[k for k in NOISE_KINDS if k != "mixed"], default=None,
                   help="corrupt the image first (to demo the model on a clean photo)")
    p.add_argument("--level", type=float, default=0.3, help="noise level used with --add-noise")
    p.add_argument("--max-side", type=int, default=1024, help="downscale larger images to this size")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    cfg, trained = load_run(args.run_dir)
    channels = cfg["input_shape"][-1]
    fc = to_fully_convolutional(trained, cfg["model"], channels, cfg["depth"], cfg["base_filters"], cfg["dncnn_layers"])
    multiple = model_pad_multiple(cfg["model"], cfg["depth"])

    src = Path(args.input)
    image = Image.open(src).convert("L" if channels == 1 else "RGB")
    image.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
    img = np.asarray(image, dtype=np.float32)[..., None] if channels == 1 else np.asarray(image, np.float32)
    img = img / 255.0

    noisy = img
    panels = [("Input", img)]
    if args.add_noise:
        import tensorflow as tf

        tf.random.set_seed(args.seed)
        noisy = add_noise(img[None], NoiseConfig(args.add_noise, args.level, args.level)).numpy()[0]
        panels = [("Original", img), (f"Noisy ({args.add_noise} {args.level:g})", noisy)]

    denoised = denoise_array(fc, noisy, multiple)
    panels.append(("Denoised", denoised))

    out = Path(args.output) if args.output else src.with_name(src.stem + "_denoised.png")
    to_uint8(denoised).save(out)
    compare_path = out.with_name(out.stem + "_comparison.png")
    save_side_by_side(panels, compare_path)
    if args.add_noise:
        to_uint8(noisy).save(out.with_name(out.stem + "_noisy.png"))
        mse_n = float(np.mean((noisy - img) ** 2))
        mse_d = float(np.mean((denoised - img) ** 2))
        print(f"PSNR vs original: noisy {10 * np.log10(1 / mse_n):.2f} dB -> denoised {10 * np.log10(1 / max(mse_d, 1e-10)):.2f} dB")
    print(f"Saved {out} and {compare_path}")


if __name__ == "__main__":
    main()
