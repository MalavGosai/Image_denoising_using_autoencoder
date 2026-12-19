#!/usr/bin/env python
"""Compare several trained runs on the *same* noisy test images.

Example
    python compare.py --runs runs/<conv_ae_run> runs/<unet_ae_run> runs/<dncnn_run>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import denoiser  # noqa: F401
from tensorflow import keras

from denoiser.data import get_splits, make_fixed_pairs
from denoiser.evaluation import REFERENCE_LEVEL, denoise, per_image_metrics
from denoiser.noise import NoiseConfig
from denoiser.utils import find_weights, load_json, save_json
from denoiser.visualize import plot_model_comparison


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run directories to compare")
    p.add_argument("--out", default="runs/_compare")
    p.add_argument("--samples", type=int, default=None, help="limit the number of test images")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)

    runs = [Path(r) for r in args.runs]
    cfgs = [load_json(r / "config.json") for r in runs]
    first = cfgs[0]
    for r, c in zip(runs, cfgs):
        if c["dataset"] != first["dataset"] or c["input_shape"] != first["input_shape"]:
            raise SystemExit(f"{r} was trained on a different dataset/shape than {runs[0]}; cannot compare fairly.")

    splits = get_splits(first["dataset"], first["val_fraction"], first["seed"], first["limit_train"], first["limit_test"])
    clean = splits["test"][: args.samples] if args.samples else splits["test"]

    # Build each noisy test set once and share it between all models.
    noisy_sets, baseline = {}, {}
    for kind, level in REFERENCE_LEVEL.items():
        noisy, _ = make_fixed_pairs(clean, NoiseConfig(kind, level, level), seed=args.seed)
        psnr_vals, ssim_vals = per_image_metrics(clean, noisy)
        noisy_sets[kind] = noisy
        baseline[kind] = {"psnr": float(psnr_vals.mean()), "ssim": float(ssim_vals.mean())}

    table = {}
    for run in runs:
        model = keras.models.load_model(find_weights(run), compile=False)
        row = {"params": int(model.count_params())}
        for kind, noisy in noisy_sets.items():
            psnr_vals, ssim_vals = per_image_metrics(clean, denoise(model, noisy, args.batch_size))
            row[kind] = {"psnr": float(psnr_vals.mean()), "ssim": float(ssim_vals.mean())}
        table[run.name] = row

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"dataset": first["dataset"], "samples": int(len(clean)), "baseline": baseline, "models": table},
              out / "compare.json")
    plot_model_comparison(baseline, table, out / "compare.png")

    kinds = list(REFERENCE_LEVEL)
    header = "| Model | Params | " + " | ".join(f"{k.replace('_', ' ')} {REFERENCE_LEVEL[k]:g}" for k in kinds) + " |"
    lines = [
        f"# Model comparison ({first['dataset']}, {len(clean)} test images)",
        "",
        "Cells show PSNR (dB) / SSIM. Same noisy images for every model.",
        "",
        header,
        "|" + "---|" * (len(kinds) + 2),
        "| *noisy input* | - | " + " | ".join(f"{baseline[k]['psnr']:.2f} / {baseline[k]['ssim']:.3f}" for k in kinds) + " |",
    ]
    for name, row in table.items():
        cells = " | ".join(f"{row[k]['psnr']:.2f} / {row[k]['ssim']:.3f}" for k in kinds)
        lines.append(f"| {name} | {row['params']:,} | {cells} |")
    (out / "compare.md").write_text("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved compare.md / compare.json / compare.png in {out}/")


if __name__ == "__main__":
    main()
