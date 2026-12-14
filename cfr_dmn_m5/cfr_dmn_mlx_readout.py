"""Batch-one frozen FP64 gallery for the MLX low-latency path."""

from collections import defaultdict

import numpy as np

from .cfr_dmn_geometry import _support_kernel
from .cfr_dmn_readout import CFRDMNReadout, _weights


class MLXReadout(CFRDMNReadout):
    """Reuse fixture-only work while retaining both frozen margins on the CPU."""

    def __init__(self, bundle_dir=None):
        super().__init__(bundle_dir)
        identity, angular = (self.states[k] for k in ("identity_kernel", "angular_kernel"))
        shared_keys = (key for key in identity if key.startswith(("bank", "mu", "sd", "bandwidth")))
        if not all(np.array_equal(identity[key], angular[key]) for key in shared_keys):
            raise ValueError("Expected identical identity and angular support banks")
        self._shared_kernel = _support_kernel(identity)

        groups = defaultdict(list)
        for i, segment in enumerate(self.devices):
            groups[segment.stop - segment.start].append((i, np.arange(segment.start, segment.stop)))
        self._median_groups = [(np.asarray(i), np.stack(rows)) for i, rows in
                               (zip(*group) for group in groups.values())]
        rotation = self.states["rotation"]
        self._device_slots = [np.flatnonzero(rotation["shared_0"] == i) for i in range(len(self.names))]
        self._rotation_delta = rotation["shared_4"] - rotation["shared_3"]
        self._rotation_order = [np.flatnonzero(rotation[f"plane{i}_4"]) for i in range(2)]

    def _identity_angular(self, shared):
        support = self._shared_kernel(shared)
        identity, angular = (self.states[k] for k in ("identity_kernel", "angular_kernel"))
        return support @ identity["coef"] + identity["center"], support @ angular["coef"] + angular["center"]

    def _session_medians(self, distances):
        if len(distances) != 1:
            return super()._session_medians(distances)

        spread = self.states["bank"]["sample_spread"]
        near = np.empty(self.devices[-1].stop)
        values = np.empty((len(near), spread.shape[1]))
        for slots, indexes, k in self.sessions:
            ds = distances[0, indexes]
            pick = np.argpartition(ds, k - 1, axis=1)[:, :k]
            r = np.take_along_axis(ds, pick, axis=1)
            chosen = np.take_along_axis(indexes, pick, axis=1)
            near[slots] = ds.min(1)
            values[slots] = np.einsum("gk,gkd->gd", _weights(-r ** 2 / 2), spread[chosen])

        q = np.empty((1, len(self.devices)))
        med = np.empty((1, len(self.devices), spread.shape[1]))
        for groups, rows in self._median_groups:
            q[0, groups] = np.median(near[rows], axis=1)
            med[0, groups] = np.median(values[rows], axis=1)
        return q, med

    def _rotate(self, keys, values, q):
        state = self.states["rotation"]
        shared = (keys @ state["shared_1"].T - state["shared_2"]) / np.sqrt(keys.shape[1])
        device_p = _weights(-.5 * q * q)
        out = np.empty_like(values)
        for i in range(2):
            inputs, cols, slopes, bias = (state[f"head{i}_{j}"] for j in range(4))
            white, inverse, u, v, theta = (state[f"plane{i}_{j}"] for j in range(5))
            signal = (values[:, inputs] @ slopes.T - bias) / np.sqrt(len(inputs))
            weights = np.empty_like(shared)
            for c, slots in enumerate(self._device_slots):
                weights[:, slots] = device_p[:, c, None] * np.minimum(_weights(shared[:, slots]), _weights(signal[:, slots]))

            origin = state["origin"][cols]
            rotated = (values[:, cols] - origin) @ white
            angles = .5 * weights * theta
            cosine, sine = np.cos(angles) - 1., np.sin(angles)
            order = self._rotation_order[i]
            for sequence in (order, reversed(order)):
                for j in sequence:
                    a, b = rotated @ u[j], rotated @ v[j]
                    cm, sn = cosine[:, j], sine[:, j]
                    rotated += (cm * a - sn * b)[:, None] * u[j] + (sn * a + cm * b)[:, None] * v[j]
            out[:, cols] = origin + rotated @ inverse + weights @ self._rotation_delta[:, cols]
        return out
