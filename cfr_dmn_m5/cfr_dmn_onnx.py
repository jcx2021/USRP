"""TensorFlow-free CFR-DMN encoder with ONNX Runtime."""
from collections import Counter
import json
from pathlib import Path

import numpy as np


DEFAULT_COREML_FORMAT = "NeuralNetwork"
DEFAULT_COREML_COMPUTE_UNITS = "CPUOnly"


class ONNXEncoder:
    def __init__(self, bundle_dir=None, provider="cpu", *, threads=4, profile_path=None,
                 coreml_format=DEFAULT_COREML_FORMAT, coreml_compute_units=DEFAULT_COREML_COMPUTE_UNITS):
        import onnxruntime as ort

        if provider not in ("cpu", "coreml"):
            raise ValueError("provider must be cpu or coreml")
        bundle = Path(bundle_dir) if bundle_dir is not None else Path(__file__).resolve().parent
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        self.provider_options = {}
        if provider == "coreml":
            if "CoreMLExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CoreMLExecutionProvider is unavailable in this ONNX Runtime build")
            if coreml_format not in {"MLProgram", "NeuralNetwork"}:
                raise ValueError(f"Unsupported CoreML model format: {coreml_format!r}")
            if coreml_compute_units not in {"CPUOnly", "CPUAndGPU", "CPUAndNeuralEngine", "ALL"}:
                raise ValueError(f"Unsupported CoreML compute units: {coreml_compute_units!r}")
            # MLProgram failed to compile this graph on the M5. NeuralNetwork with
            # CPUOnly preserved the reference decisions in the first Mac run.
            coreml_options = {
                "ModelFormat": coreml_format,
                "MLComputeUnits": coreml_compute_units,
                "RequireStaticInputShapes": "1",
            }
            if profile_path is not None:
                coreml_options["ProfileComputePlan"] = "1"
            providers.insert(0, ("CoreMLExecutionProvider", coreml_options))
            self.provider_options["CoreMLExecutionProvider"] = coreml_options.copy()
        if profile_path is not None:
            target = Path(profile_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            options.enable_profiling = True
            options.profile_file_prefix = str(target)
        self._profile = profile_path is not None
        self.session = ort.InferenceSession(str(bundle / "encoder_cfr_dmn.onnx"), options, providers=providers)
        self.session.disable_fallback()
        self.providers = self.session.get_providers()
        if provider == "coreml" and self.providers[0] != "CoreMLExecutionProvider":
            raise RuntimeError(f"CoreML failed to initialize; active providers: {self.providers}")
        self.input_name = self.session.get_inputs()[0].name
        if len(self.session.get_outputs()) != 19:
            raise ValueError("Expected 16 encoder outputs and 3 analytic outputs")

    def __call__(self, field):
        field = np.asarray(field, dtype=np.float32, order="C")
        if field.shape != (1, 512, 512, 2):
            raise ValueError(f"Expected batch-one NHWC coherent field, got {field.shape}")
        values = self.session.run(None, {self.input_name: field})
        return tuple(values[:16]), tuple(values[16:])

    def finish_profile(self):
        """Summarize ORT events by execution provider, which can include whole partitions."""
        if not self._profile:
            return None
        trace = Path(self.session.end_profiling())
        self._profile = False
        counts = Counter()
        durations_us = Counter()
        for event in json.loads(trace.read_text(encoding="utf-8")):
            provider = event.get("args", {}).get("provider")
            if event.get("cat") == "Node" and provider:
                counts[provider] += 1
                durations_us[provider] += event.get("dur", 0)
        return {
            "trace": str(trace),
            "execution_events_by_provider": dict(counts),
            "summed_event_duration_ms_by_provider": {provider: us / 1_000 for provider, us in durations_us.items()},
            "requested_provider_options": self.provider_options,
        }
