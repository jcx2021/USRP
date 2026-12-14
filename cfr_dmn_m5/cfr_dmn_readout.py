"""The frozen CFR-DMN gallery and two margins, with NumPy as the only numerical dependency."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .cfr_dmn_geometry import _adapt, _distance, _null_spread, _support_kernel

THRESHOLD = 2.240668671366159
FROZEN_SHA256 = "0e848bc7f49508bc0d9e4f731d2ebb51bd02cd1f14397b6713a2993fa72a9269"
ENCODER_SHA256 = "ba36509b69a9e69e8bccea4e214031904b3af502f4ca9deab0a082d781372107"
SPECTRA = ("envelope", "frequency_modes", "time_modes")


def _weights(logits, axis=-1):
    p = np.exp(logits - logits.max(axis=axis, keepdims=True))
    return p / p.sum(axis=axis, keepdims=True)


def _shared_distance(state):
    origin = state["centers"].mean(0)
    offset = state["centers"] - origin
    precision = (state["precision"] + state["precision"].T) * .5
    bank = offset @ precision
    norm = (bank * offset).sum(1)

    def distance(x):
        z = x - origin
        energy = ((z @ precision) * z).sum(1)
        return np.sqrt(np.maximum(energy[:, None] + norm - 2 * z @ bank.T, 0))

    return distance


def _support(state):
    kernel = _support_kernel(state)
    return lambda inputs: kernel(inputs) @ state["coef"] + state["center"]


def _unit(x, center):
    z = x - center
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)


def _texture(profiles):
    bands = [p.reshape(len(p), 16, 32) for p in profiles]
    contrast = []
    for band in bands:
        for width in (1, 4, 8):
            pairs = band.reshape(len(band), 16, -1, 2, width).mean(-1)
            contrast.append(np.sqrt(((pairs[..., 0] - pairs[..., 1]) ** 2).mean(-1)))
    shape = [b.mean(2) - p.mean(1, keepdims=True) for b, p in zip(bands, profiles)]
    flat = [np.logaddexp.reduce(b - b.mean(2, keepdims=True), axis=2) - np.log(32.) for b in bands]
    return tuple(np.column_stack(p) for p in (contrast, shape, flat))


class CFRDMNReadout:
    def __init__(self, bundle_dir=None):
        root = Path(bundle_dir) if bundle_dir is not None else Path(__file__).resolve().parent
        info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        gallery = root / "gallery_cfr_dmn.npz"
        with gallery.open("rb") as stream:
            if (info["schema_version"], info["frozen_sha256"], info["frozen_encoder_sha256"], info["threshold"],
                    info["gallery_sha256"]) != (1, FROZEN_SHA256, ENCODER_SHA256, THRESHOLD, sha256(stream.read()).hexdigest()):
                raise ValueError("Gallery manifest does not match the frozen CFR-DMN deployment")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as packet:
                self.states = {prefix: {k.split("/", 1)[1]: packet[k] for k in packet if k.startswith(prefix + "/")}
                               for prefix in info["gallery_sections"]}
                self.threshold = float(packet["threshold"])
        st = self.states
        self.names = tuple(st["encoder"]["classes"].tolist())
        if self.names != tuple(info["classes"]) or self.threshold != THRESHOLD:
            raise ValueError("Gallery contains a different frozen threshold or class map")
        self.fields = tuple(info["encoder_fields"])
        self.identity, self.angular, self.coherent, self.individual = map(
            _support, (st[k] for k in ("identity_kernel", "angular_kernel", "coherent_kernel", "individual_kernel")))
        self.identity_distance = _shared_distance(st["adapter"])
        self.individual_distance = _shared_distance(st["decision"])
        groups = st["sessions"]
        self.sessions = [(groups[f"slots{i}"], groups[f"indexes{i}"], int(groups[f"k{i}"]))
                         for i in range(info["session_groups"])]
        self.devices = [slice(int(a), int(b)) for a, b in st["sessions"]["device_slices"]]
        self.texture_norm = (st["registration"]["registered"] ** 2).sum(1)

    def _identity_angular(self, shared):
        return self.identity(shared), self.angular(shared)

    def _session_medians(self, distances):
        spread = self.states["bank"]["sample_spread"]
        near = np.empty((self.devices[-1].stop, len(distances)))
        values = np.empty((*near.shape, spread.shape[1]))
        for slots, idx, k in self.sessions:
            ds = distances[:, idx].transpose(1, 0, 2)
            pick = np.argpartition(ds, k - 1, axis=2)[:, :, :k]
            r = np.take_along_axis(ds, pick, axis=2)
            chosen = np.take_along_axis(idx[:, None, :], pick, axis=2)
            near[slots] = ds.min(2)
            values[slots] = np.einsum("gnk,gnkd->gnd", _weights(-r ** 2 / 2), spread[chosen])
        q = np.column_stack([np.median(near[g], axis=0) for g in self.devices])
        med = np.stack([np.median(values[g], axis=0) for g in self.devices], axis=1)
        return q, med

    def _register(self, h, s, tex):
        bank, reg = self.states["bank"], self.states["registration"]
        keys = ((h - bank["mu"]) / bank["scale"]) @ bank["axes"].T
        distances = _distance(keys, bank["bank"]) / np.maximum(bank["radius"], 1e-6)
        q, med = self._session_medians(distances)
        robust = (s - np.einsum("nc,ncd->nd", _weights(-q * q / 2), med)) / bank["spread_sd"]
        z, registered = (np.column_stack(tex) - reg["mu"]) / reg["channel_scale"], reg["registered"]
        td = np.maximum((z * z).sum(1)[:, None] + self.texture_norm - 2 * z @ registered.T, 0.)
        centered = s[:, None, :] - reg["scatter_centers"]
        sd = np.sqrt(np.maximum(((centered @ reg["scatter_precision"]) * centered).sum(-1), 0.)) ** 2
        measured, scatter, enrolled = td.argmin(1), sd.argmin(1), q.argmin(1)
        joint = (sd / reg["scatter_radius"] + td / reg["texture_radius"]).argmin(1)
        a = s - (z - registered[np.where(scatter == enrolled, enrolled, measured)]) @ reg["coef"]
        b = s - ((z - registered[joint]) @ reg["coef"]) * (measured == scatter)[:, None]
        low = np.column_stack((a, tex[0], tex[2])) @ reg["axes"].T
        return keys, q, np.column_stack((s, reg["pair_scale"] * a, reg["scale"] * low, reg["second_scale"] * b)), robust

    def _rotate(self, keys, values, q):
        st = self.states["rotation"]
        devices, axes, bias, means, targets = (st[f"shared_{i}"] for i in range(5))
        shared = (keys @ axes.T - bias) / np.sqrt(keys.shape[1])
        device_p = _weights(-.5 * q * q)
        out = np.empty_like(values)
        for i in range(2):
            inputs, cols, slopes, bias = (st[f"head{i}_{j}"] for j in range(4))
            white, inverse, u, v, theta = (st[f"plane{i}_{j}"] for j in range(5))
            signal = (values[:, inputs] @ slopes.T - bias) / np.sqrt(len(inputs))
            weights = np.empty_like(shared)
            for c in range(len(self.names)):
                idx = devices == c
                weights[:, idx] = device_p[:, c, None] * np.minimum(_weights(shared[:, idx]), _weights(signal[:, idx]))
            origin = st["origin"][cols]
            rotated = (values[:, cols] - origin) @ white
            order = range(weights.shape[1])
            for sequence in (order, reversed(order)):
                for j in sequence:
                    angle = .5 * weights[:, j] * theta[j]
                    a, b = rotated @ u[j], rotated @ v[j]
                    cm, sn = np.cos(angle) - 1., np.sin(angle)
                    rotated += (cm * a - sn * b)[:, None] * u[j] + (sn * a + cm * b)[:, None] * v[j]
            out[:, cols] = origin + rotated @ inverse + weights @ (targets - means)[:, cols]
        return out

    def predict(self, encoder_outputs, analytic_outputs):
        """Return scores, both normalized margins, unconditional IDs and threshold decisions."""
        if len(encoder_outputs) != len(self.fields):
            raise ValueError("Encoder output count differs from the frozen gallery manifest")
        f = dict(zip(self.fields, (np.asarray(v, dtype=np.float64) for v in encoder_outputs)))
        state = self.states
        st, coh = state["encoder"], state["coherent"]
        cells = [((f[k] - st[k + "_center"]) / st[k + "_scale"]) @ st[k + "_basis"].T for k in ("cell0", "cell1", "cell2")]
        shared = [f["native"], *cells, f["mean0"], f["mean1"], f["mean2"]]
        identity, angular = self._identity_angular(shared)
        power, phase, envelope = map(np.asarray, analytic_outputs)
        blocks = [((raw - coh[f"mu{i}"]) / coh[f"sd{i}"]) @ coh[f"axes{i}"].T for i, raw in enumerate((power, phase))]
        h = np.column_stack((_unit(f["native"], st["native_center"]), st["identity_scale"] * _unit(identity, st["student_center"]),
                             st["angular_scale"] * _unit(angular, st["angular_center"]), coh["scale"] * _unit(self.coherent(blocks), coh["center"])))
        errors = []
        for k in SPECTRA:
            centered, basis = f[k] - st[k + "_center"], st[k + "_basis"]
            residual = centered - (centered @ basis.T) @ basis
            errors.append(np.sqrt((residual.reshape(len(h), 16, 32) ** 2).mean(-1)))
        local = [f[k] for k in ("spread", "difference0", "difference1", "std0", "std1", "std2")]
        s = np.column_stack((self.individual([*local, *errors]), st["individual_scale"] * np.column_stack(errors)))
        keys, q, core, z = self._register(h, s, _texture([f[k] for k in SPECTRA]))
        adapter, scales, decision = (state[k] for k in ("adapter", "scales", "decision"))
        identity_distance = self.identity_distance(_adapt(adapter, h, q))
        identity = ((identity_distance - adapter["radii"]).min(1) - adapter["val_mu"]) / adapter["val_sd"]
        null = state["null_spread"]
        temporal = _null_spread(envelope, (null["order"], null["inverse"]))
        desc = np.column_stack((core, scales["scale"] * self._rotate(keys, z, q), scales["band_scale"] * temporal))
        group = decision["family"][_distance(keys, decision["anchors"]).argmin(1)]
        energy = ((desc - decision["family_centers"][group]) / decision["profile_sd"]) ** 2
        mean = np.maximum(energy.mean(1), 1e-12)
        profile = np.log(np.maximum(np.column_stack(((energy ** 2).mean(1) / mean ** 2, energy.max(1) / mean)), 1e-12))
        full = np.column_stack((desc, decision["feature_scale"] * profile))
        individual = ((self.individual_distance(full) - decision["radii"]).min(1) - decision["val_mu"]) / decision["val_sd"]
        score = identity + individual
        if not np.isfinite(score).all():
            raise ValueError("CFR-DMN readout returned a nonfinite score")
        return dict(score=score, nearest=identity_distance.argmin(1), is_known=score <= self.threshold,
                    identity_margin=identity, individual_margin=individual)
