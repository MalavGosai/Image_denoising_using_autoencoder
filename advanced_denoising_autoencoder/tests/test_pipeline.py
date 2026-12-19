"""End-to-end tests: real CLI runs on the offline synthetic dataset (tiny models)."""
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT


def run(*args):
    result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, f"{args}\n--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    return result.stdout


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("runs")
    common = ["train.py", "--dataset", "synthetic", "--depth", "2", "--base-filters", "4", "--dncnn-layers", "4",
              "--epochs", "1", "--limit-train", "192", "--limit-test", "48", "--batch-size", "32",
              "--sweep-samples", "32", "--sample-every", "1", "--runs-dir", base]
    run(*common, "--model", "conv_ae", "--run-name", "ae", "--noise-kind", "mixed")
    run(*common, "--model", "dncnn", "--run-name", "dn", "--loss", "mse")
    return base


def test_training_writes_all_artifacts(runs):
    run_dir = runs / "ae"
    for name in ("config.json", "best.keras", "final.keras", "history.json", "history.csv",
                 "training_curves.png", "samples/epoch_001.png", "eval/report.json", "eval/report.md",
                 "eval/comparison.png", "eval/comparison_by_noise.png", "eval/noise_sweep.png"):
        assert (run_dir / name).exists(), name


def test_history_has_quality_metrics(runs):
    import json

    history = json.loads((runs / "ae" / "history.json").read_text())
    assert {"loss", "val_loss", "psnr", "val_psnr", "ssim", "val_ssim"} <= set(history)


def test_evaluate_cli_with_other_noise(runs, tmp_path):
    out = run("evaluate.py", runs / "ae", "--noise-kind", "speckle", "--noise-low", "0.3", "--noise-high", "0.3",
              "--sweep-samples", "32", "--out", tmp_path / "eval")
    assert "speckle 0.3" in out and (tmp_path / "eval" / "report.json").exists()


def test_denoise_image_handles_odd_size(runs, tmp_path):
    src = tmp_path / "photo.png"
    Image.fromarray((np.random.rand(45, 61, 3) * 255).astype("uint8")).save(src)
    run("denoise_image.py", "--run-dir", runs / "ae", "--input", src, "--add-noise", "gaussian", "--level", "0.2")
    out = Image.open(tmp_path / "photo_denoised.png")
    assert out.size == (61, 45) and out.mode == "RGB"
    assert (tmp_path / "photo_denoised_comparison.png").exists()


def test_compare_cli(runs, tmp_path):
    run("compare.py", "--runs", runs / "ae", runs / "dn", "--out", tmp_path / "cmp", "--samples", "48")
    for name in ("compare.json", "compare.md", "compare.png"):
        assert (tmp_path / "cmp" / name).exists()
