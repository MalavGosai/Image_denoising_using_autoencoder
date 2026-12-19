# Advanced Image Denoising with Autoencoders

Train convolutional autoencoders (TensorFlow / Keras) to remove synthetic noise from images,
then measure and compare how well they do it.

Compared with a minimal single-script autoencoder, this project adds:

- **Three architectures**: plain conv autoencoder, U-Net autoencoder (skip connections), DnCNN (residual denoiser)
- **Four noise models**: Gaussian, salt & pepper, speckle, and a per-image mix, with a random noise *level* per image (blind denoising)
- **Fresh noise every epoch**, generated inside the `tf.data` pipeline
- **Perceptual losses**: SSIM and an SSIM + L1 blend, plus PSNR / SSIM tracked during training
- **Proper evaluation**: held-out validation split, fixed-seed test noise, noise-level sweeps, error heat maps
- **Model comparison** on identical noisy images
- **Denoise your own image files** at any size
- Callbacks (checkpointing, early stopping, LR scheduling, sample grids per epoch), TensorBoard, tests

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
```

## Quick start

```bash
python train.py                                   # U-Net AE on Fashion-MNIST, Gaussian noise
python train.py --model conv_ae --dataset mnist --epochs 20
python train.py --dataset cifar10 --noise-kind mixed --augment
python train.py --dataset synthetic_gray --epochs 3   # fully offline sanity check
```

Everything for a run lands in `runs/<run-name>/`:

| File | What it is |
|---|---|
| `eval/comparison.png` | clean / noisy / denoised rows with per-image PSNR, plus an |error| heat map |
| `eval/comparison_by_noise.png` | the same images under Gaussian, salt & pepper and speckle noise |
| `eval/noise_sweep.png` | PSNR and SSIM of noisy vs denoised images as noise increases |
| `eval/report.md` / `report.json` | headline numbers and sweep tables |
| `training_curves.png` | loss, PSNR and SSIM per epoch (train vs validation) |
| `samples/epoch_XXX.png` | the same validation images denoised as training progresses |
| `best.keras`, `final.keras` | best-validation checkpoint and last model |
| `config.json`, `history.csv/json` | exact settings and per-epoch metrics |

## Compare architectures

```bash
scripts/benchmark.sh                                    # trains all three, then compares
DATASET=cifar10 NOISE=mixed EPOCHS=30 scripts/benchmark.sh --augment

python compare.py --runs runs/<run_a> runs/<run_b>      # compare existing runs
```

`compare.py` evaluates every model on the *same* noisy test images and writes `compare.md`, `compare.json` and `compare.png`.

## Re-evaluate or denoise your own images

```bash
# Different noise than the model was trained on
python evaluate.py runs/<run> --noise-kind salt_pepper --noise-low 0.3 --noise-high 0.3

# Any image size; add --add-noise to demo on a clean photo
python denoise_image.py --run-dir runs/<run> --input photo.png
python denoise_image.py --run-dir runs/<run> --input photo.png --add-noise gaussian --level 0.3
```

A model only denoises the kind of image it was trained on. A model trained on MNIST will not clean up
photographs; train on `--dataset cifar10` (colour, natural images) for that.

## Architectures

| `--model` | Idea | Notes |
|---|---|---|
| `conv_ae` | Encoder, bottleneck, decoder | Classic baseline; detail is lost in the bottleneck |
| `unet_ae` (default) | Same, plus skip connections | Skips carry fine detail past the bottleneck, so sharper output |
| `dncnn` | Predicts the noise and subtracts it | No downsampling; uses `2 x --base-filters` channels |

`--depth` sets the number of downsampling stages (`conv_ae`, `unet_ae`); `--base-filters` sets the width.
28x28 inputs are zero-padded to a multiple of `2^depth` inside the model and cropped back automatically.

## Noise models

`--noise-kind` with `--noise-low` / `--noise-high` (the level is sampled per image from that range;
set both equal for a fixed level).

| Kind | Level means | Default range |
|---|---|---|
| `gaussian` | std-dev of additive noise | 0.1 - 0.5 |
| `speckle` | std-dev of multiplicative noise | 0.1 - 0.5 |
| `salt_pepper` | fraction of pixels set to black or white | 0.05 - 0.3 |
| `mixed` | a random kind per image (salt & pepper uses level / 2) | 0.1 - 0.5 |

## Losses

`--loss mse | mae | ssim | mix` (default `mix`, 0.84 x (1 - SSIM) + 0.16 x L1). `mse` optimises PSNR most directly;
`ssim` / `mix` usually give visibly sharper structure. Try both with `compare.py`.

## Useful options

```
--limit-train N      train on only N images (fast experiments)
--augment            random horizontal flips
--sample-every N     save a sample grid every N epochs (0 = off)
--tensorboard        log to runs/<run>/tensorboard
--patience / --lr-patience   early-stopping and LR-halving patience
```

## Project layout

```
advanced_denoising_autoencoder/
├── train.py              train + evaluate a model
├── evaluate.py           re-evaluate a run (optionally with different noise)
├── compare.py            compare several runs on identical noisy images
├── denoise_image.py      denoise an image file of any size
├── scripts/benchmark.sh  train all architectures and compare them
├── denoiser/
│   ├── noise.py          four noise models (vectorised TF ops)
│   ├── data.py           datasets, tf.data pipeline, offline synthetic data
│   ├── models.py         conv_ae, unet_ae, dncnn, fully-convolutional transfer
│   ├── losses.py         SSIM / mix losses, PSNR / SSIM metrics
│   ├── callbacks.py      checkpoint, early stopping, LR schedule, sample grids
│   ├── evaluation.py     metrics, noise sweeps, reports
│   ├── visualize.py      all figures
│   └── utils.py          seeding, run directories, JSON helpers
└── tests/                pytest suite (unit + end-to-end CLI tests)
```

## Tests

```bash
python -m pytest tests -q
```

The end-to-end tests train tiny models on the built-in synthetic dataset, so they run offline in about two minutes.

## Notes

- **Memory:** CIFAR-10 is held in memory as float32 (about 1.5 GB). Use `--limit-train` on small machines.
- **BatchNorm momentum** is set to 0.9 instead of Keras' 0.99. With 0.99, moving averages lag on small datasets
  and validation metrics look much worse than they really are.
- **Reproducibility:** `--seed` controls initialisation and shuffling; test-set noise uses a fixed seed so results are
  comparable between runs and models.
