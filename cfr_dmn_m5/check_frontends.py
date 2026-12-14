"""Check coherent field geometry and arithmetic separately from model scoring."""

import argparse
import sys
import json
from pathlib import Path
import platform

import numpy as np

# Also support running this file directly from an existing station script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cfr_dmn_m5"

from .cfr_dmn_frontends import FIELD_SHAPE, FRAME_SAMPLES, HOP, make_frontend


def field_metrics(reference, result):
    result = np.asarray(result)
    if result.shape != FIELD_SHAPE or result.dtype != np.float32:
        raise ValueError(f"bad coherent field: shape={result.shape}, dtype={result.dtype}")
    if not np.isfinite(result).all():
        raise FloatingPointError("non-finite coherent field")
    difference = result.astype(np.float64) - reference
    ref_norm = np.linalg.norm(reference.ravel().astype(np.float64))
    return {"max_abs_error": float(np.max(np.abs(difference))),
            "relative_l2_error": float(np.linalg.norm(difference.ravel()) / (ref_norm or 1.0))}


def run(candidates):
    rng = np.random.default_rng(42)
    reference = make_frontend("scipy")
    cases = (("official_80_shape_synthetic", FRAME_SAMPLES[80_000_000]),
             ("n310_60_shape_synthetic", FRAME_SAMPLES[60_000_000]),
             ("zero_large_groups", HOP * HOP), ("partial_right_boundary", HOP * 701 + 47),
             ("all_zero", FRAME_SAMPLES[60_000_000]))
    rows = []
    for name, length in cases:
        if name == "all_zero":
            iq = np.zeros(length, dtype=np.complex64)
        else:
            values = rng.standard_normal((length, 2), dtype=np.float32) * np.float32(0.1)
            iq = values.view(np.complex64).reshape(-1)
        expected = reference(iq)
        rows.append({"profile": name, "samples": length,
                     "frontends": {key: field_metrics(expected, frontend(iq))
                                   for key, frontend in candidates.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", choices=("vdsp", "mlx", "mlx-cpu"), action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = {}
    for name in args.frontend or ("vdsp", "mlx"):
        if name == "mlx-cpu":
            import mlx.core as mx

            candidates[name] = make_frontend("mlx", stream=mx.cpu)
        else:
            candidates[name] = make_frontend(name)
    rows = run(candidates)
    ok = all(errors["relative_l2_error"] <= 2e-5
             for row in rows for errors in row["frontends"].values())
    report = {"platform": platform.platform(), "reference": "scipy",
              "signal": "synthetic", "passed": ok, "cases": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
