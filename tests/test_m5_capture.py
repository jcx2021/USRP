"""Exercise legacy and current station APIs without an SDR or a trained model."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cfr_dmn_m5 import n310_capture
from cfr_dmn_m5.bench_m5 import signed_dat
from usrp_detector import n310_stream as rx


class CaptureTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.radio = Mock()
        self.radio.get_rx_rate.return_value = 61_440_000
        self.stream = self.radio.get_rx_stream.return_value
        self.stream.get_max_num_samps.return_value = 65536
        self.radio.get_master_clock_rate.return_value = 122_880_000
        self.fault = None
        api = rx.uhd or Mock()
        self.types = api.types
        if rx.uhd is None:
            self.types.TimeSpec.from_ticks.side_effect = (
                lambda tick, rate: SimpleNamespace(to_ticks=lambda hz: tick)
            )
        for change in (patch.object(rx, "uhd", api), patch.object(api.types, "RXMetadata", SimpleNamespace),
                       patch.object(api.usrp, "MultiUSRP", return_value=self.radio),
                       patch.object(n310_capture, "sleep")):
            change.start()
            self.addCleanup(change.stop)
        self.stream.recv.side_effect = self.receive

    def receive(self, block, md):
        self.assertEqual(self.stream.issue_stream_cmd.call_count, 1)
        i = self.stream.recv.call_count - 1
        tick = 1000 + i * len(block) + (1 if i and self.fault == "gap" else 0)
        md.error_code = self.types.RXMetadataErrorCode.none
        md.has_time_spec = self.fault != "timestamp"
        md.out_of_sequence = self.fault == "sequence"
        md.time_spec = self.types.TimeSpec.from_ticks(tick, 61_440_000)
        if self.fault == "overflow":
            md.error_code = self.types.RXMetadataErrorCode.overflow
            md.strerror = lambda: "overflow"
        block.fill(0.25j)
        return len(block)

    def capture(self, *extra):
        self.path = self.folder / ((self.fault or "tone") + ".dat")
        self.stamp = self.path.with_suffix(".dat.json")
        argv = ["capture", "--out", str(self.path), "--frames", "1", *extra]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            n310_capture.main()

    def test_record_and_readback(self):
        self.capture()
        report = signed_dat(self.path)
        record = report["capture"]
        self.assertEqual(record["sha256"], report["sha256"])
        self.assertEqual((record["raw_samples"], record["dat_samples"]), (3_072_000, 3_000_000))
        self.assertEqual(record["last_rx_sample_tick"], 1000 + 3_072_000 - 1)
        self.assertEqual(self.stream.issue_stream_cmd.call_count, 2)
        self.assertEqual(self.path.stat().st_size, 24_000_000)
        np.testing.assert_allclose(np.memmap(self.path, mode="r", dtype="<c8")[64:-64], 0.25j, atol=2e-3)
        with self.path.open("r+b") as f:
            f.write(b"changed!")
        with self.assertRaisesRegex(ValueError, "metadata"):
            signed_dat(self.path)

    def test_external_five_item_stream_reads_actual_rate(self):
        legacy = SimpleNamespace(uhd=rx.uhd, N310Config=rx.N310Config)
        legacy._open_rx_stream = lambda cfg: (self.radio, self.stream, 0, None, None)
        self.radio.get_rx_rate.return_value = 62_500_000
        with patch.dict(sys.modules, n310_stream=legacy), self.assertRaisesRegex(RuntimeError, "61440000"):
            self.capture("--station", str(Path(rx.__file__).parent))
        self.radio.get_rx_rate.assert_called_once_with(0)
        self.stream.issue_stream_cmd.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_errors_stop_stream_and_write_failure_only(self):
        for fault in ("sequence", "gap", "timestamp", "overflow"):
            with self.subTest(fault=fault):
                self.fault = fault
                self.stream.reset_mock()
                with self.assertRaises(RuntimeError):
                    self.capture()
                self.assertEqual(self.stream.issue_stream_cmd.call_count, 2)
                self.assertFalse(self.path.exists())
                self.assertEqual(json.loads(self.stamp.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
