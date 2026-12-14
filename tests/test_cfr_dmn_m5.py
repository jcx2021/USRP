"""Public, CPU-only regression checks for CFR-DMN entry points."""

from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cfr_dmn_m5 import CFRDMNDetector, bench_m5, n310_replay, verify_ring
from cfr_dmn_m5.bundle import require_bundle
from cfr_dmn_m5.cfr_dmn_pacer import DeadlinePacer


class ReplayTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_warmup_and_accounting(self):
        verify_ring.check_boundaries(self.folder)
        verify_ring.check_warmup_slots()
        verify_ring.check_replay_warmup(self.folder)

    def test_missing_bundle_before_loading_runtime(self):
        with patch.dict(os.environ, CFR_DMN_BUNDLE=""):
            with self.assertRaisesRegex(FileNotFoundError, "encoder_cfr_dmn_mlx.npz"):
                CFRDMNDetector(frontend="mlx", backend="mlx")
            cli = ["replay", "missing.dat", "--out", str(self.folder / "report.json")]
            with patch.object(sys, "argv", cli), redirect_stderr(StringIO()) as log, self.assertRaises(SystemExit):
                n310_replay.main()
            self.assertIn("CFR_DMN_BUNDLE", log.getvalue())
        for name in ("manifest.json", "gallery_cfr_dmn.npz", "encoder_cfr_dmn_mlx.json", "encoder_cfr_dmn_mlx.npz"):
            (self.folder / name).touch()
        with patch.dict(os.environ, CFR_DMN_BUNDLE=str(self.folder)):
            self.assertEqual(require_bundle(None, {"mlx"}), self.folder.resolve())
        with self.assertRaisesRegex(FileNotFoundError, "encoder_cfr_dmn.onnx"):
            require_bundle(self.folder, {"mlx", "cpu"})
        with self.assertRaisesRegex(FileNotFoundError, "reference/expected.json"):
            require_bundle(self.folder, {"mlx"}, reference=True)

    def test_reference_files_are_checked(self):
        ref = self.folder / "reference"
        ref.mkdir()
        data = dict(sample_rate_hz=80_000_000, threshold=bench_m5.THRESHOLD,
                    frames=[dict(path="frame.npy", sha256="invalid")])
        (ref / "expected.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(FileNotFoundError, "frame.npy"):
            bench_m5.references(self.folder)
        (ref / "frame.npy").write_bytes(b"invalid frame")
        with self.assertRaisesRegex(ValueError, "校验"):
            bench_m5.references(self.folder)

    def test_station_sidecar_without_digest(self):
        path = self.folder / "station.dat"
        with path.open("wb") as stream:
            stream.truncate(24_000_000)
        meta = dict(mode="record", status="complete", sample_rate_hz=60_000_000,
                    segment_samples=3_000_000, dat_samples=3_000_000, capture_file=path.name,
                    rx_contiguous=False, segment_ticks=[0])
        sidecar = path.with_suffix(".dat.json")
        sidecar.write_text(json.dumps(meta))
        self.assertFalse(bench_m5.signed_dat(path)["capture_digest_verified"])
        for changes in (dict(status="failed"), dict(sha256=None), dict(sha256="bad"),
                        dict(segment_samples=600_000), dict(mode="live")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                sidecar.write_text(json.dumps(dict(meta, **changes)))
                bench_m5.signed_dat(path)

    def test_legacy_overflow_cannot_split_a_model_frame(self):
        path = self.folder / "partial.dat"
        path.write_bytes(bytes(8))
        path.with_suffix(".overflow.json").write_text(json.dumps({"segment_sec": 0.01}))
        with self.assertRaisesRegex(ValueError, "断点"):
            bench_m5.signed_dat(path)

    def test_auto_fallback_does_not_hide_explicit_kqueue_error(self):
        with patch("cfr_dmn_m5.cfr_dmn_pacer.system", return_value="Darwin"), \
                patch("cfr_dmn_m5.cfr_dmn_pacer.machine", return_value="arm64"), \
                patch("cfr_dmn_m5.cfr_dmn_pacer._KqueueClock", side_effect=RuntimeError("compiler")), \
                patch.object(DeadlinePacer, "_init_mach") as fallback:
            with DeadlinePacer("auto") as pacer:
                self.assertIn("compiler", pacer.fallback_reason)
            fallback.assert_called_once_with()
            with self.assertRaisesRegex(RuntimeError, "compiler"):
                DeadlinePacer("kqueue")
