#!/usr/bin/env python
"""Re-evaluate a finished run (optionally with different noise than it was trained on).

Examples
    python evaluate.py runs/<run>
    python evaluate.py runs/<run> --noise-kind salt_pepper --noise-low 0.3 --noise-high 0.3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import denoiser  # noqa: F401
from tensorflow import keras

from denoiser.data import get_splits
from denoiser.evaluation import evaluate_run
from denoiser.noise import NOISE_KINDS, NoiseConfig
from denoiser.utils import find_weights, load_json


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--weights", default=None, help="checkpoint to load (default: best.keras)")
    p.add_argument("--noise-kind", choices=NOISE_KINDS, default=None, help="default: the run's training noise")
    p.add_argument("--noise-low", type=float, default=None)
    p.add_argument("--noise-high", type=float, default=None)
    p.add_argument("--out", default=None, help="output folder (default: <run_dir>/eval)")
    p.add_argument("--samples", type=int, default=10, help="images shown in the comparison grid")
    p.add_argument("--sweep-samples", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    cfg = load_json(run_dir / "config.json")
    model = keras.models.load_model(args.weights or find_weights(run_dir), compile=False)
    splits = get_splits(cfg["dataset"], cfg["val_fraction"], cfg["seed"], cfg["limit_train"], cfg["limit_test"])

    if args.noise_kind or args.noise_low is not None or args.noise_high is not None:
        kind = args.noise_kind or cfg["noise"]["kind"]
        noise = NoiseConfig.from_args(kind, args.noise_low, args.noise_high)
    else:
        noise = NoiseConfig(**cfg["noise"])

    out = Path(args.out) if args.out else run_dir / "eval"
    results = evaluate_run(
        model,
        splits["test"],
        noise,
        out,
        seed=args.seed,
        batch_size=args.batch_size,
        n_grid=args.samples,
        sweep_samples=args.sweep_samples,
        title=cfg.get("run_name", run_dir.name),
    )
    h = results["headline"]
    print(f"{noise.label}: PSNR {h['noisy_psnr']:.2f} -> {h['denoised_psnr']:.2f} dB, "
          f"SSIM {h['noisy_ssim']:.4f} -> {h['denoised_ssim']:.4f}")
    print(f"Report and figures written to {out}/")


if __name__ == "__main__":
    main()
