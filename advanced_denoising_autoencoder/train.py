#!/usr/bin/env python
"""Train a denoising autoencoder and evaluate it.

Examples
    python train.py                                              # U-Net AE on Fashion-MNIST
    python train.py --model conv_ae --dataset mnist --epochs 20
    python train.py --dataset cifar10 --model unet_ae --noise-kind mixed --augment
    python train.py --dataset synthetic_gray --epochs 3          # offline sanity check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import denoiser  # noqa: F401  (sets TF log level before TensorFlow is imported)
from tensorflow import keras

from denoiser.callbacks import build_callbacks
from denoiser.data import DATASETS, get_splits, make_eval_dataset, make_fixed_pairs, make_train_dataset
from denoiser.evaluation import evaluate_run
from denoiser.losses import get_loss, psnr, ssim
from denoiser.models import MODEL_NAMES, build_model
from denoiser.noise import NOISE_KINDS, NoiseConfig
from denoiser.utils import make_run_dir, save_json, set_seed, timestamp
from denoiser.visualize import plot_training_curves


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--dataset", choices=DATASETS, default="fashion_mnist")
    g.add_argument("--val-fraction", type=float, default=0.1, help="share of train images held out for validation")
    g.add_argument("--limit-train", type=int, default=None, help="use only the first N training images")
    g.add_argument("--limit-test", type=int, default=None, help="use only the first N test images")
    g.add_argument("--augment", action="store_true", help="random horizontal flips (good for natural images)")

    g = p.add_argument_group("noise")
    g.add_argument("--noise-kind", choices=NOISE_KINDS, default="gaussian")
    g.add_argument("--noise-low", type=float, default=None, help="lowest noise level (default depends on kind)")
    g.add_argument("--noise-high", type=float, default=None, help="highest noise level; equal to low = fixed level")

    g = p.add_argument_group("model")
    g.add_argument("--model", choices=MODEL_NAMES, default="unet_ae")
    g.add_argument("--depth", type=int, default=3, help="downsampling stages (conv_ae / unet_ae)")
    g.add_argument("--base-filters", type=int, default=32)
    g.add_argument("--dncnn-layers", type=int, default=8)

    g = p.add_argument_group("optimisation")
    g.add_argument("--loss", choices=("mse", "mae", "ssim", "mix"), default="mix")
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--batch-size", type=int, default=128)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--patience", type=int, default=6, help="early-stopping patience (epochs)")
    g.add_argument("--lr-patience", type=int, default=3, help="epochs without improvement before halving the LR")

    g = p.add_argument_group("output")
    g.add_argument("--runs-dir", default="runs")
    g.add_argument("--run-name", default=None)
    g.add_argument("--sample-every", type=int, default=5, help="save a sample grid every N epochs (0 = off)")
    g.add_argument("--tensorboard", action="store_true")
    g.add_argument("--skip-eval", action="store_true", help="skip the final evaluation")
    g.add_argument("--sweep-samples", type=int, default=1000, help="test images used for noise-level sweeps")
    g.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> Path:
    args = parse_args(argv)
    set_seed(args.seed)

    splits = get_splits(args.dataset, args.val_fraction, args.seed, args.limit_train, args.limit_test)
    input_shape = tuple(int(d) for d in splits["train"].shape[1:])
    noise = NoiseConfig.from_args(args.noise_kind, args.noise_low, args.noise_high)

    run_name = args.run_name or f"{timestamp()}_{args.dataset}_{args.model}_{noise.kind}"
    run_dir = make_run_dir(args.runs_dir, run_name)

    model = build_model(args.model, input_shape, args.depth, args.base_filters, args.dncnn_layers)
    model.compile(
        optimizer=keras.optimizers.Adam(args.lr, clipnorm=1.0),
        loss=get_loss(args.loss),
        metrics=[psnr, ssim],
    )

    config = {
        **vars(args),
        "run_name": run_name,
        "input_shape": list(input_shape),
        "noise": noise.to_dict(),
        "params": int(model.count_params()),
        "train_images": int(len(splits["train"])),
    }
    save_json(config, run_dir / "config.json")
    print(f"Run:   {run_dir}")
    print(f"Model: {model.name}, {model.count_params():,} parameters, input {input_shape}")
    print(f"Data:  {args.dataset} ({len(splits['train'])} train / {len(splits['val'])} val / {len(splits['test'])} test)")
    print(f"Noise: {noise.label}, loss: {args.loss}\n")

    # Fixed noisy validation set -> comparable val metrics every epoch.
    val_noisy, val_clean = make_fixed_pairs(splits["val"], noise, seed=args.seed + 1)
    train_ds = make_train_dataset(splits["train"], noise, args.batch_size, args.seed, args.augment)
    val_ds = make_eval_dataset(val_noisy, val_clean, args.batch_size)

    callbacks = build_callbacks(
        run_dir,
        sample_noisy=val_noisy[:8],
        sample_clean=val_clean[:8],
        patience=args.patience,
        lr_patience=args.lr_patience,
        sample_every=args.sample_every,
        tensorboard=args.tensorboard,
    )
    # shuffle=False: the tf.data pipeline already reshuffles every epoch.
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, shuffle=False, verbose=2
    )

    model.save(run_dir / "final.keras")
    save_json(history.history, run_dir / "history.json")
    plot_training_curves(history.history, run_dir / "training_curves.png")

    if not args.skip_eval:
        best_path = run_dir / "best.keras"
        best = keras.models.load_model(best_path, compile=False) if best_path.exists() else model
        results = evaluate_run(
            best,
            splits["test"],
            noise,
            run_dir / "eval",
            batch_size=args.batch_size,
            sweep_samples=args.sweep_samples,
            title=f"{run_name}",
        )
        h = results["headline"]
        print(f"\nTest set ({noise.label}):")
        print(f"  PSNR  noisy {h['noisy_psnr']:.2f} dB  ->  denoised {h['denoised_psnr']:.2f} dB  ({h['psnr_gain']:+.2f})")
        print(f"  SSIM  noisy {h['noisy_ssim']:.4f}     ->  denoised {h['denoised_ssim']:.4f}  ({h['ssim_gain']:+.4f})")

    print(f"\nEverything saved in {run_dir}/")
    return run_dir


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
