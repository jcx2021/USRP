"""Single-segment CFR-DMN inference for the N310 station and offline replay."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

# Older station scripts import cfr_dmn_detector directly from this directory.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cfr_dmn_m5"

from .bundle import require_bundle


OFFICIAL_RATE = 80_000_000
N310_RATE = 60_000_000
PERIOD_NS = 50_000_000
FRAME_SAMPLES = {OFFICIAL_RATE: 4_000_000, N310_RATE: 3_000_000}


@dataclass(frozen=True)
class Prediction:
    is_known: bool
    individual_id: int | None
    individual_name: str | None
    candidate_id: int
    candidate_name: str
    score: float
    identity_margin: float
    individual_margin: float
    elapsed_ms: float

    @property
    def decision(self) -> int:
        return self.individual_id if self.individual_id is not None else -1


class CFRDMNDetector:
    def __init__(self, bundle_dir=None, *, sample_rate_hz=N310_RATE,
                 frontend="vdsp", backend="coreml", profile_path=None, mlx_readout="optimized", mlx_packed_output=True,
                 coreml_format=None, coreml_compute_units=None):
        from .cfr_dmn_frontends import make_frontend
        from .cfr_dmn_readout import CFRDMNReadout

        if sample_rate_hz not in FRAME_SAMPLES:
            raise ValueError("sample_rate_hz must be 60000000 or 80000000")
        self.sample_rate_hz = sample_rate_hz
        self.samples_per_frame = FRAME_SAMPLES[sample_rate_hz]
        if backend not in ("mlx", "cpu", "coreml"):
            raise ValueError(f"unknown backend {backend!r}")
        self.bundle_dir = require_bundle(bundle_dir, {backend})
        self.frontend_name = frontend
        self.backend_name = backend
        self.readout_name = "frozen"
        readout_type = CFRDMNReadout
        if mlx_readout not in ("frozen", "optimized"):
            raise ValueError("MLX readout must be frozen or optimized")
        if backend == "mlx":
            from .cfr_dmn_mlx import MLXEncoder

            self.encoder = MLXEncoder(self.bundle_dir, packed_output=mlx_packed_output)
            if mlx_readout == "optimized":
                from .cfr_dmn_mlx_readout import MLXReadout

                readout_type = MLXReadout
                self.readout_name = "optimized"
        else:
            from .cfr_dmn_onnx import ONNXEncoder

            overrides = {}
            if coreml_format is not None:
                overrides["coreml_format"] = coreml_format
            if coreml_compute_units is not None:
                overrides["coreml_compute_units"] = coreml_compute_units
            self.encoder = ONNXEncoder(self.bundle_dir, provider=backend, profile_path=profile_path, **overrides)
        self.frontend = make_frontend(frontend)
        self.readout = readout_type(self.bundle_dir)

    def coherent_field(self, iq: np.ndarray):
        if (not isinstance(iq, np.ndarray) or iq.dtype != np.complex64
                or iq.shape != (self.samples_per_frame,)):
            raise ValueError(f"expected {self.samples_per_frame} native complex64 I/Q samples"
                             f" at {self.sample_rate_hz} samples/s")
        return self.frontend(iq)

    def _encode(self, field):
        if self.frontend_name == "mlx" and self.backend_name != "mlx":
            field = np.asarray(field)
        return self.encoder(field)

    def _decision(self, features, started_ns):
        outputs = self.readout.predict(*features)
        candidate = int(outputs["nearest"][0])
        accepted = bool(outputs["is_known"][0])
        name = self.readout.names[candidate]
        score = float(outputs["score"][0])
        identity_margin = float(outputs["identity_margin"][0])
        individual_margin = float(outputs["individual_margin"][0])
        if not all(map(np.isfinite, (score, identity_margin, individual_margin))):
            raise FloatingPointError("non-finite CFR-DMN score or margin")
        return Prediction(accepted, candidate if accepted else None, name if accepted else None,
                          candidate, name, score, identity_margin, individual_margin,
                          (perf_counter_ns() - started_ns) / 1e6)

    def predict_field(self, field, *, started_ns=None) -> Prediction:
        if started_ns is None:
            started_ns = perf_counter_ns()
        return self._decision(self._encode(field), started_ns)

    def predict_iq(self, iq: np.ndarray) -> Prediction:
        started_ns = perf_counter_ns()
        return self.predict_field(self.coherent_field(iq), started_ns=started_ns)

    def profile_iq(self, iq: np.ndarray) -> dict:
        """Separate synchronized diagnostic run with an explicit device boundary."""
        start = perf_counter_ns()
        field = self.coherent_field(iq)
        if self.frontend_name == "mlx":
            import mlx.core as mx

            mx.eval(field)
        ready = perf_counter_ns()
        features = self._encode(field)
        encoded = perf_counter_ns()
        self._decision(features, start)
        return {"start_ns": start, "field_ready_ns": ready, "encoded_ns": encoded,
                "done_ns": perf_counter_ns()}
