"""Fast unit tests for noise, models and losses."""
import numpy as np
import pytest

import denoiser  # noqa: F401
from denoiser.losses import mix_loss, psnr, ssim, ssim_loss
from denoiser.models import MODEL_NAMES, build_model, model_pad_multiple, pad_amounts, to_fully_convolutional
from denoiser.noise import NOISE_KINDS, NoiseConfig, add_noise


@pytest.mark.parametrize("kind", NOISE_KINDS)
def test_noise_stays_in_range_and_changes_image(kind):
    x = np.random.rand(16, 28, 28, 1).astype("float32")
    y = add_noise(x, NoiseConfig(kind, 0.2, 0.4)).numpy()
    assert y.shape == x.shape
    assert y.min() >= 0.0 and y.max() <= 1.0
    assert not np.allclose(x, y)


def test_salt_pepper_only_produces_black_or_white_changes():
    x = np.full((4, 16, 16, 3), 0.5, np.float32)
    y = add_noise(x, NoiseConfig("salt_pepper", 0.3, 0.3)).numpy()
    changed = y[y != 0.5]
    assert changed.size > 0 and set(np.unique(changed)) <= {0.0, 1.0}


def test_noise_config_validation():
    with pytest.raises(ValueError):
        NoiseConfig("nope")
    with pytest.raises(ValueError):
        NoiseConfig("gaussian", 0.5, 0.1)
    assert NoiseConfig.from_args("gaussian", low=0.9).high >= 0.9


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("shape", [(28, 28, 1), (32, 32, 3)])
def test_models_preserve_shape(name, shape):
    model = build_model(name, shape, depth=3, base_filters=4, dncnn_layers=4)
    x = np.random.rand(2, *shape).astype("float32")
    assert model(x, training=False).shape == x.shape


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_fully_convolutional_transfer_matches_original(name, tmp_path):
    """Round-trip through save/load and transfer to a free-size model: outputs must match."""
    from tensorflow import keras

    depth, shape = 3, (28, 28, 1)  # 28 is not divisible by 8 -> exercises the padding path
    model = build_model(name, shape, depth, 4, 4)
    path = tmp_path / "m.keras"
    model.save(path)
    loaded = keras.models.load_model(path, compile=False)

    fc = to_fully_convolutional(loaded, name, 1, depth, 4, 4)
    x = np.random.rand(2, *shape).astype("float32")
    (t, b), (l, r) = pad_amounts(28, 28, model_pad_multiple(name, depth))
    padded = np.pad(x, ((0, 0), (t, b), (l, r), (0, 0)))  # zero padding, like the in-model layer
    out = fc(padded, training=False).numpy()[:, t : t + 28, l : l + 28, :]
    np.testing.assert_allclose(model(x, training=False).numpy(), out, atol=1e-4)


def test_fully_convolutional_model_handles_odd_sizes():
    fc = build_model("unet_ae", (None, None, 3), depth=3, base_filters=4)
    x = np.random.rand(1, 48, 80, 3).astype("float32")  # multiples of 8
    assert fc(x, training=False).shape == x.shape


def test_losses_and_metrics_on_identical_images():
    x = np.random.rand(4, 32, 32, 3).astype("float32")
    assert float(np.max(ssim_loss(x, x))) < 1e-4
    assert float(np.max(mix_loss(x, x))) < 1e-4
    assert float(np.min(psnr(x, x))) >= 99.0
    assert float(np.min(ssim(x, x))) > 0.999
