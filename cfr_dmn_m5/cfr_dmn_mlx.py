"""Device-native CFR-DMN frozen encoder and analytic fields for single-frame MLX."""

from functools import partial
from hashlib import sha256
import json
from math import prod
import operator
from pathlib import Path

import numpy as np

from .cfr_dmn_analytic import analytic_fields, resize_bilinear
from .cfr_dmn_readout import ENCODER_SHA256


def _operators(mx):
    def conv(x, w, stride, dilation, pads, groups):
        low, high = zip(*pads)
        return mx.conv_general(x, w, stride=tuple(stride), padding=(low, high),
                               kernel_dilation=tuple(dilation), groups=groups)

    def batch_norm(x, gain, bias, mu, variance, eps):
        scale = gain * mx.rsqrt(variance + eps)
        return x * scale + (bias - mu * scale)

    def pool(x, size):
        n, h, w, c = x.shape
        kh, kw = size
        rows, cols = h // kh, w // kw
        patches = x[:, :rows * kh, :cols * kw].reshape(n, rows, kh, cols, kw, c)
        return mx.mean(patches, axis=(2, 4))

    def to_batch(x, params):
        (bh, bw), (pad_h, pad_w) = params
        y = mx.pad(x, ((0, 0), tuple(pad_h), tuple(pad_w), (0, 0)))
        n, h, w, c = y.shape
        y = y.reshape(n, h // bh, bh, w // bw, bw, c).transpose(2, 4, 0, 1, 3, 5)
        return y.reshape(n * bh * bw, h // bh, w // bw, c)

    def to_space(x, params):
        (bh, bw), ((top, bottom), (left, right)) = params
        n, h, w, c = x.shape
        y = x.reshape(bh, bw, n // (bh * bw), h, w, c).transpose(2, 3, 0, 4, 1, 5)
        y = y.reshape(n // (bh * bw), h * bh, w * bw, c)
        return y[:, top:h * bh - bottom, left:w * bw - right]

    def matmul(a, b, transpose):
        tr_a, tr_b = transpose
        return (a.T if tr_a else a) @ (b.T if tr_b else b)

    # Functions with static parameters receive them last. Simple elementwise
    # operations use MLX overloads directly.
    plain = {"AddV2": operator.add, "BiasAdd": operator.add, "Sub": operator.sub, "Mul": operator.mul,
             "RealDiv": operator.truediv, "Pow": operator.pow, "Square": mx.square,
             "SquaredDifference": lambda a, b: mx.square(a - b), "Maximum": mx.maximum,
             "Sqrt": mx.sqrt, "Relu": lambda a: mx.maximum(a, 0), "Sigmoid": mx.sigmoid,
             "Complex": lambda a, b: a.astype(mx.complex64) + 1j * b.astype(mx.complex64),
             "FFT": mx.fft.fft, "ComplexAbs": mx.abs, "Log": mx.log}
    parameterized = {
        "FusedBatchNormV3": batch_norm, "AvgPool": pool, "SpaceToBatchND": to_batch, "BatchToSpaceND": to_space,
        "MatMul": matmul, "ExpandDims": mx.expand_dims, "Squeeze": lambda x, axes: mx.squeeze(x, tuple(axes)),
        "StridedSlice": operator.getitem, "Reshape": lambda x, shape: x.reshape(tuple(shape)),
        "Transpose": lambda x, axes: mx.transpose(x, tuple(axes)),
        "Tile": lambda x, copies: mx.tile(x, tuple(copies)),
        "BroadcastTo": lambda x, shape: mx.broadcast_to(x, tuple(shape)),
        "Mean": lambda x, p: mx.mean(x, axis=tuple(p[0]) if isinstance(p[0], list) else p[0], keepdims=p[1]),
        "ResizeBilinear": lambda x, p: resize_bilinear(x, p[0], p[1], mx, align_corners=p[2], half_pixel=p[3]),
        "GatherV2": lambda x, p: mx.take(x, p[0], axis=p[1]),
    }
    return conv, plain, parameterized


class MLXEncoder:
    """Accept one NHWC field. An existing MLX array flows straight into the encoder."""

    def __init__(self, bundle_dir=None, *, compile_graph=True, device=None, packed_output=True):
        import mlx.core as mx

        self.mx = mx
        root = Path(bundle_dir) if bundle_dir is not None else Path(__file__).resolve().parent
        path = root / "encoder_cfr_dmn_mlx.npz"
        stem = root / "encoder_cfr_dmn_mlx.json"
        plan = json.loads(stem.read_text(encoding="utf-8"))
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (plan["schema_version"] != 1 or plan["frozen_encoder_sha256"] != ENCODER_SHA256
                or plan["frozen_output_tensors"] != manifest["frozen_output_tensors"]):
            raise ValueError("MLX encoder plan differs from the frozen CFR-DMN manifest")
        with path.open("rb") as stream:
            if sha256(stream.read()).hexdigest() != plan["weights_sha256"]:
                raise ValueError("MLX encoder weight digest mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                constants = {name: mx.array(archive[name]) for name in archive}
        self.device = mx.default_device() if device is None else device
        conv, plain, parameterized = _operators(mx)
        steps = []
        for kind, refs, params in plan["nodes"]:
            if kind == "constant":
                steps.append((constants[params], (), ()))
                continue
            if kind == "conv":
                fn, end = partial(conv, **params), ()
            elif kind == "ConcatV2":
                fn, end = partial(mx.concatenate, axis=params), ()
                refs = [tuple(refs)]
            elif kind in plain:
                fn, end = plain[kind], ()
            else:
                if kind == "StridedSlice":
                    params = tuple(Ellipsis if p == "..." else slice(*p) if isinstance(p, list) else p
                                   for p in params)
                if kind == "GatherV2":
                    params = (mx.array(params[0], mx.int32), params[1])
                fn, end = parameterized[kind], (params,)
            steps.append((fn, refs, end))
        outputs = plan["outputs"]

        def run(field):
            vals = [field]
            for fn, refs, end in steps:
                if not refs:
                    vals.append(fn)
                elif isinstance(refs[0], tuple):
                    vals.append(fn([vals[i] for i in refs[0]]))
                else:
                    vals.append(fn(*(vals[i] for i in refs), *end))
            return tuple(vals[i] for i in outputs) + analytic_fields(field, mx)

        self._packed_output = packed_output
        if packed_output:
            # Inspect the lazy shapes once. No encoder kernels run for this probe.
            with mx.stream(self.device):
                shapes = tuple(tuple(t.shape) for t in run(mx.zeros((1, 512, 512, 2), dtype=mx.float32)))
            offset = 0
            views = []
            for shape in shapes:
                size = prod(shape)
                views.append((slice(offset, offset + size), shape))
                offset += size
            self._views = tuple(views)

            def packed(field):
                return mx.concatenate(tuple(t.reshape(-1) for t in run(field)))

            forward = packed
        else:
            forward = run
        self._forward = mx.compile(forward) if compile_graph else forward

    def __call__(self, field):
        mx = self.mx
        if field.shape != (1, 512, 512, 2):
            raise ValueError("MLX CFR-DMN expects one [1,512,512,2] coherent field")
        with mx.stream(self.device):
            if not isinstance(field, mx.array):
                field = mx.array(field)
            if field.dtype != mx.float32:
                raise ValueError("MLX CFR-DMN expects a float32 coherent field")
            out = self._forward(field)
            mx.eval(out)
        if self._packed_output:
            packed = np.asarray(out)
            host = tuple(packed[part].reshape(shape) for part, shape in self._views)
        else:
            host = tuple(np.asarray(t) for t in out)
        return host[:-3], host[-3:]
