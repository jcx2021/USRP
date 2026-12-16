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
        self.first_master_tick = 2000
        self.fault = None
        api = rx.uhd or Mock()
        self.types = api.types
        if rx.uhd is None:
            self.types.TimeSpec.from_ticks.side_effect = (
                lambda tick, rate: SimpleNamespace(
                    to_ticks=lambda hz: int((tick // rate) * hz) + int((tick % rate) / rate * hz + 0.5)
                )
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
        tick = self.first_master_tick + 2 * i * len(block)
        if i:
            tick += {"gap": 2, "overlap": -2}.get(self.fault, 0)
        md.error_code = self.types.RXMetadataErrorCode.none
        md.has_time_spec = self.fault != "timestamp"
        md.out_of_sequence = self.fault == "sequence"
        md.time_spec = self.types.TimeSpec.from_ticks(tick, 122_880_000)
        if self.fault == "overflow":
            md.error_code = self.types.RXMetadataErrorCode.overflow
            md.strerror = lambda: "overflow"
        block.fill(0.25j)
        return len(block)

    def capture(self, *extra, name="tone", frames=1):
        self.path = self.folder / ((self.fault or name) + ".dat")
        self.stamp = self.path.with_suffix(".dat.json")
        argv = ["capture", "--out", str(self.path), "--frames", str(frames), *extra]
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

    def test_external_half_sample_capture(self):
        self.first_master_tick = 184326719  # Next packet starts at master tick 184328711.
        anchor = self.types.TimeSpec.from_ticks(self.first_master_tick, 122_880_000).to_ticks(61_440_000)
        for length in (5, 6):
            with self.subTest(length=length):
                self.radio.reset_mock()
                opened = (self.radio, self.stream, 0, np.empty(996, np.complex64),
                          SimpleNamespace(), 61_440_000)
                station = SimpleNamespace(uhd=rx.uhd, N310Config=rx.N310Config,
                                          _open_rx_stream=lambda cfg: opened[:length],
                                          resample_hw_to_60mhz=rx.resample_hw_to_60mhz)
                with patch.dict(sys.modules, n310_stream=station):
                    self.capture("--station", str(Path(rx.__file__).parent), name=f"station-{length}", frames=2)
                record = signed_dat(self.path)["capture"]
                self.assertEqual(record["actual_master_clock_hz"], 122_880_000)
                self.assertEqual(record["segment_ticks"], [anchor, anchor + 3_072_000])
                self.assertEqual(record["first_rx_sample_tick"], anchor)
                self.assertEqual(record["last_rx_sample_tick"], anchor + 2 * 3_072_000 - 1)
                self.assertEqual(record["timestamp_gaps"], 0)
                self.assertEqual(record["hardware_overflows"], 0)
                self.radio.get_master_clock_rate.assert_called_once_with()
                if length == 5:
                    self.radio.get_rx_rate.assert_called_once_with(0)
                else:
                    self.radio.get_rx_rate.assert_not_called()

    def test_invalid_master_clock(self):
        self.radio.get_master_clock_rate.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "clock"):
            self.capture()
        self.stream.issue_stream_cmd.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_errors_stop_stream_and_write_failure_only(self):
        self.first_master_tick = 184326719
        errors = {"sequence": "out-of-sequence", "gap": "master tick", "overlap": "master tick",
                  "timestamp": "missing RX timestamp", "overflow": "RX overflow"}
        for fault, reason in errors.items():
            with self.subTest(fault=fault):
                self.fault = fault
                self.stream.reset_mock()
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.capture()
                self.assertEqual(self.stream.issue_stream_cmd.call_count, 2)
                self.assertFalse(self.path.exists())
                self.assertEqual(json.loads(self.stamp.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
