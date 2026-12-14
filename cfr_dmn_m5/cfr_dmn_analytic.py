"""Frozen CFR-DMN analytic fields for a normalized 512 × 512 coherent frame."""

import numpy as np


def resize_bilinear(field, height, width, xp=np, *, align_corners=False, half_pixel=True):
    """NHWC bilinear interpolation with the frozen TensorFlow coordinate rule."""
    def indices(length, target):
        scale = (length - 1) / (target - 1) if align_corners and target > 1 else length / target
        grid = xp.arange(target, dtype=xp.float32)
        pos = (grid + 0.5) * scale - 0.5 if half_pixel else grid * scale
        left = xp.floor(pos)
        return (xp.clip(left, 0, length - 1).astype(xp.int32),
                xp.clip(left + 1, 0, length - 1).astype(xp.int32), pos - left)

    y0, y1, wy = indices(field.shape[1], height)
    x0, x1, wx = indices(field.shape[2], width)
    left, right = xp.take(field, x0, axis=2), xp.take(field, x1, axis=2)
    horizontal = left + (right - left) * wx.reshape(1, 1, width, 1)
    top, bottom = xp.take(horizontal, y0, axis=1), xp.take(horizontal, y1, axis=1)
    return top + (bottom - top) * wy.reshape(1, height, 1, 1)


def analytic_fields(field, xp=np):
    """Return the log-power, phase and envelope fields in frozen order."""
    if field.ndim != 4 or field.shape[1:] != (512, 512, 2) or field.dtype != xp.float32:
        raise ValueError("Expected float32 coherent fields shaped [batch,512,512,2]")
    batch = field.shape[0]

    def pool(values):
        _, height, width, channels = values.shape
        rows, cols = height // 16, width // 16
        cells = values[:, :rows * 16, :cols * 16].reshape(batch, rows, 16, cols, 16, channels)
        return xp.mean(cells, axis=(2, 4))

    energy = xp.sum(field * field, axis=-1, keepdims=True)
    coherent = pool(field)
    power = xp.concatenate((xp.log(pool(energy) + 1e-8),
                            xp.log(xp.sum(coherent * coherent, axis=-1, keepdims=True) + 1e-8)), axis=-1)
    phase = []
    for a, b, ea, eb in ((field[:, 1:], field[:, :-1], energy[:, 1:], energy[:, :-1]),
                         (field[:, :, 1:], field[:, :, :-1], energy[:, :, 1:], energy[:, :, :-1])):
        product = xp.stack((xp.sum(a * b, axis=-1), a[..., 1] * b[..., 0] - a[..., 0] * b[..., 1]), axis=-1)
        scale = xp.maximum(xp.sqrt(pool(ea) * pool(eb)), 1e-8)
        phase.append((pool(product) / scale).reshape(batch, -1))
    high = (field - resize_bilinear(coherent, 512, 512, xp)).reshape(batch, 512, 8, 64, 2)
    centered = high - xp.mean(high, axis=-2, keepdims=True)
    amplitude = xp.sqrt(xp.sum(centered * centered, axis=-1))
    envelope = xp.log(xp.mean(amplitude ** 2, axis=-1) + 1e-8).transpose(0, 2, 1)
    return power.reshape(batch, -1), xp.concatenate(phase, axis=-1), envelope
