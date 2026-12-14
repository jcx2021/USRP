"""NumPy geometry for the frozen CFR-DMN radial adapter and temporal envelope."""

import numpy as np


def _distance(x, centers):
    return np.linalg.norm(x[:, None, :] - centers, axis=-1)


def _support_kernel(state):
    blocks = [(state[f"bank{i}"], state[f"mu{i}"], state[f"sd{i}"], state[f"bandwidth{i}"])
              for i in range(sum(key.startswith("bank") for key in state))]
    norms = [(bank * bank).sum(1) for bank, *_ in blocks]

    def apply(inputs):
        kernel = 0.
        for x, (bank, mu, sd, width), norm in zip(inputs, blocks, norms):
            z = (x - mu) / sd
            dot = z @ bank.T
            d2 = np.maximum((z * z).sum(1)[:, None] + norm - 2 * dot, 0.)
            kernel += (np.exp(-d2 / (bank.shape[1] * width)) + dot / bank.shape[1]) / len(blocks)
        return kernel

    return apply


def _null_spread(envelope, order):
    rows = envelope.reshape(-1, 8, 32, 16).astype(np.float64)
    covariance, directions = [], []
    for offset, permutation in enumerate(order):
        view = rows[..., offset::2].transpose(0, 2, 1, 3)
        view = view - view.mean(-1, keepdims=True)
        view -= view.mean(-2, keepdims=True)
        cov = view @ view.swapaxes(-2, -1)
        covariance.append(cov)
        directions.append(np.linalg.eigh(cov)[1][..., -1][..., permutation])
    energy = sum(np.trace(c, axis1=-2, axis2=-1) for c in covariance)
    projected = sum(np.sum((u @ c) * u, axis=-1) for u, c in zip(directions, reversed(covariance)))
    sigma = np.sqrt(((projected - energy[..., None] / 7) ** 2).mean(-1))
    return .5 * (np.log(sigma / 128 + 1e-8) - np.log(energy / 128 + 1e-8))


def _adapt(st, h, q):
    delta = np.zeros_like(h)
    for i in (1, 2):
        prefix, part = f"b{i}_", slice(128 * i, 128 * (i + 1))
        coords = (h[:, part] - st[prefix + "origin"]) @ st[prefix + "white"]
        axes = st[prefix + "axes"]
        disc = coords @ axes.T
        orth = coords - disc @ axes
        radius = np.linalg.norm(orth, axis=1)
        amount = st[prefix + "ratio"] * q.min(1) / np.maximum(radius, 1e-8) - 1
        delta[:, part] = ((orth @ st[prefix + "inverse"]) * amount[:, None]
                          - np.column_stack((np.ones(len(h)), disc)) @ st[prefix + "beta"])
    white, axes = st["global_white"], st["global_axes"]
    shift = delta @ white
    shift -= (shift @ axes.T) @ axes
    disc = (h - st["global_origin"]) @ white @ axes.T
    centers = st["centers_disc"]
    residual = disc - centers[_distance(disc, centers).argmin(1)]
    residual -= np.column_stack((np.ones(len(h)), disc)) @ st["offset"]
    return h + (shift - residual @ st["coef"]) @ st["global_inverse"]
