"""Denoising architectures.

conv_ae   Plain convolutional autoencoder: everything must squeeze through the
          bottleneck, so fine detail is lost. The classic baseline.
unet_ae   Same encoder/decoder with skip connections (U-Net). The skips carry
          high-frequency detail past the bottleneck -> sharper reconstructions.
dncnn     Residual denoiser (DnCNN): predicts the *noise* and subtracts it from
          the input. No bottleneck, no resolution change.

All three are fully convolutional. ``conv_ae`` / ``unet_ae`` downsample ``depth``
times, so the spatial size must be divisible by ``2 ** depth``; when it is not
(e.g. 28x28 MNIST with depth 3) the model zero-pads internally and crops the
output back. ``to_fully_convolutional`` rebuilds a trained model with free
spatial dimensions so it can denoise images of any size.
"""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

MODEL_NAMES = ("conv_ae", "unet_ae", "dncnn")

# Keras' default (0.99) averages over ~100 steps, which lags badly on small datasets
# and makes validation metrics look worse than they are. 0.9 tracks within ~10 steps.
BN_MOMENTUM = 0.9


def model_pad_multiple(name: str, depth: int) -> int:
    """Spatial size must be a multiple of this (1 = no constraint)."""
    return 2**depth if name in ("conv_ae", "unet_ae") else 1


def pad_amounts(h: int, w: int, multiple: int):
    """Symmetric padding ``((top, bottom), (left, right))`` up to the next multiple."""
    ph, pw = (-h) % multiple, (-w) % multiple
    return (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)


def _pad(x, h, w, multiple):
    """Optional in-model zero padding. Returns ``(padded, cropping_layer_or_None)``."""
    if h is None or w is None or multiple == 1:
        return x, None
    padding = pad_amounts(h, w, multiple)
    if padding == ((0, 0), (0, 0)):
        return x, None
    return layers.ZeroPadding2D(padding, name="pad")(x), layers.Cropping2D(padding, name="crop")


def _conv_block(x, filters: int, name: str):
    for i in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return x


def _encoder_decoder(x, channels: int, depth: int, base: int, skip: bool):
    skips = []
    for i in range(depth):  # encoder
        x = _conv_block(x, base * 2**i, f"enc{i}")
        skips.append(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)

    x = _conv_block(x, base * 2**depth, "bottleneck")  # latent representation

    for i in reversed(range(depth)):  # decoder
        x = layers.UpSampling2D(2, interpolation="bilinear", name=f"up{i}")(x)
        if skip:
            x = layers.Concatenate(name=f"skip{i}")([x, skips[i]])
        x = _conv_block(x, base * 2**i, f"dec{i}")

    return layers.Conv2D(channels, 1, activation="sigmoid", name="denoised")(x)


def _dncnn(inp, channels: int, filters: int, n_layers: int):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu", name="in_conv")(inp)
    for i in range(n_layers - 2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"mid{i}_conv")(x)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM, name=f"mid{i}_bn")(x)
        x = layers.Activation("relu", name=f"mid{i}_relu")(x)
    noise = layers.Conv2D(channels, 3, padding="same", name="noise_map")(x)
    return layers.Subtract(name="clean_estimate")([inp, noise])


def build_model(
    name: str,
    input_shape,
    depth: int = 3,
    base_filters: int = 32,
    dncnn_layers: int = 8,
) -> keras.Model:
    """Build a denoiser. ``input_shape`` is ``(H, W, C)``; H and W may be ``None``
    (fully convolutional - the caller must then pad to ``model_pad_multiple``)."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    if name == "dncnn" and dncnn_layers < 3:
        raise ValueError("dncnn needs at least 3 layers")

    h, w, c = input_shape
    inp = keras.Input(shape=(h, w, c), name="noisy_image")

    if name == "dncnn":
        out = _dncnn(inp, c, 2 * base_filters, dncnn_layers)
    else:
        x, crop = _pad(inp, h, w, 2**depth)
        x = _encoder_decoder(x, c, depth, base_filters, skip=(name == "unet_ae"))
        out = crop(x) if crop is not None else x

    return keras.Model(inp, out, name=name)


def to_fully_convolutional(
    trained: keras.Model,
    name: str,
    channels: int,
    depth: int = 3,
    base_filters: int = 32,
    dncnn_layers: int = 8,
) -> keras.Model:
    """Rebuild ``trained`` with free spatial dims and copy its weights across.

    The returned model has no internal padding: pad the image to a multiple of
    ``model_pad_multiple(name, depth)`` first and crop the result afterwards.
    """
    fc = build_model(name, (None, None, channels), depth, base_filters, dncnn_layers)
    fc.set_weights(trained.get_weights())
    return fc
