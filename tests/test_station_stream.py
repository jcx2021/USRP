"""合成 IQ 和可控的 PyUHD 替身。所有会话文件都放在临时目录。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from usrp_detector import n310_stream as rx, usrp_realtime as rt
from usrp_detector.iq_preprocess import IQPreprocessConfig, iq_to_zscore_spectrogram


class Radio:
    """Packets contain a sample tick (or None), samples and optional error flags."""

    def __init__(self, packets, rate=8):
        self.types = SimpleNamespace(
            RXMetadata=SimpleNamespace,
            RXMetadataErrorCode=SimpleNamespace(none="ok", overflow="overflow", timeout="timeout"),
            StreamMode=SimpleNamespace(start_cont="start", stop_cont="stop"),
            StreamCMD=lambda mode: SimpleNamespace(mode=mode),
        )
        self.libpyuhd = SimpleNamespace(types=SimpleNamespace(tune_request=float))
        self.usrp = Mock()
        self.rate = rate
        dev = self.usrp.MultiUSRP.return_value
        dev.get_rx_rate.return_value = rate
        dev.get_master_clock_rate.return_value = rate * 2
        dev.get_rx_gain.return_value = 49.75
        dev.get_rx_freq.return_value = rx.DEFAULT_CENTER + 1
        dev.get_rx_antenna.return_value = "TX/RX"
        dev.get_rx_stream.return_value = self
        self.packets = iter(packets)
        self.commands = []
        self.stopped = threading.Event()
        self.stop = None
        self.rx_thread = None

    def get_max_num_samps(self):
        return 512

    def issue_stream_cmd(self, cmd):
        self.commands.append(cmd.mode)
        if cmd.mode == "stop":
            self.stopped.set()

    def recv(self, buff, md, timeout):
        assert self.commands == ["start"]
        self.rx_thread = threading.current_thread()
        packet = next(self.packets)
        if isinstance(packet, Exception):
            raise packet
        if packet is None:
            self.stop.set()
            md.error_code = "timeout"
            md.out_of_sequence = False
            return 0
        tick, data, *flags = packet
        md.out_of_sequence = "sequence" in flags
        md.error_code = next((x for x in flags if x != "sequence"), "ok")
        md.has_time_spec = tick is not None
        md.time_spec = SimpleNamespace(to_ticks=lambda hz: round(tick * hz / self.rate))
        buff[:len(data)] = data
        return len(data)


class StreamTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "session.json"
        self.dat = self.path.with_suffix(".dat")
        self.cfg = rx.N310Config(master_clock_rate=16, output_sample_rate=8, warmup_frames=0,
                                 segment_sec=0.5, overflow_guard_hw_samples=0)

    def install(self, packets, rate=8):
        radio = Radio(packets, rate)
        for mock in (patch.multiple(rx, HAS_UHD=True, uhd=radio),
                     patch.multiple(rt, _HAS_UHD=True, uhd=radio)):
            mock.start()
            self.addCleanup(mock.stop)
        return radio

    def read_session(self, path=None):
        return json.loads((path or self.path).read_text(encoding="utf-8"))

    def live(self, radio, callback, on_error=None):
        live = rx.N310LiveStream(self.cfg, segment_sec=0.5, metadata_path=self.path,
                                 on_segment_60=callback, on_error=on_error)
        radio.stop = live._stop
        return live

    def assert_balance(self, stats):
        self.assertEqual(stats["input_frames"], sum(stats[k] for k in (
            "completed_frames", "failed_frames", "cancelled_frames", "dropped_frames",
            "queued_frames", "in_flight")))
        self.assertEqual(stats["dropped_frames"], len(stats["dropped_frame_indices"]))

    def test_public_configuration(self):
        cfg = rx.N310Config()
        self.assertEqual(cfg.warmup_frames, 50)
        self.assertEqual(cfg.antenna, "TX/RX")
        self.assertEqual(cfg.resolve_device_args(), rt.USRPConfig().resolve_device_args())
        self.assertIn("type=n3xx,addr=192.168.20.2,master_clock_rate=122880000", cfg.resolve_device_args())
        self.assertEqual(rx.N310Config(device_args=" custom ").resolve_device_args(), "custom")
        self.install([])
        self.assertEqual(len(rx._open_rx_stream(self.cfg)), 6)

    def test_owned_frames_multiple_segments_and_clear(self):
        seg = rx.ResampleSegmenter(1, output_rate=4, resample_p=1, resample_q=1)
        data = np.arange(10, dtype=np.complex64)
        self.assertEqual(seg.push(data[:2]), [])
        data += 2
        frames = list(seg.push_hw(data[:9]))
        data.fill(99)
        self.assertEqual(seg.pending_hw, 3)
        self.assertEqual(seg.clear(), 3)
        self.assertEqual(seg.discarded_partial_hw, 3)
        np.testing.assert_array_equal(seg.push(data[:8]), np.full((2, 4), 99))
        np.testing.assert_array_equal(frames, np.arange(8).reshape(2, 4))
        self.assertEqual(seg.emitted, 4)
        received = []
        buf = rt.IQRingBuffer(3, received.append, max_segments=1)
        data = np.arange(15, dtype=np.complex64)
        buf.push(data[:2])
        buf.push(data[2:])
        data.fill(0)
        np.testing.assert_array_equal(received, np.arange(15).reshape(5, 3))
        with self.assertRaises(ValueError):
            rx.ResampleSegmenter(1e-10)

    def test_live_discontinuities(self):
        cases = [
            ("timestamp_gaps", [], 103),
            ("timestamp_gaps", [], 101),
            ("timestamp_gaps", [], 90),
            ("missing_timestamps", [(None, [9, 9])], 500),
            ("sequence_errors", [(102, [9, 9], "sequence")], 500),
            ("hardware_overflows", [(None, [9, 9], "overflow", "sequence")], 500),
            ("rx_errors", [(None, [], "timeout")], 500),
        ]
        for counter, bad, tick in cases:
            with self.subTest(counter=counter, tick=tick):
                radio = self.install([(100, [1, 2]), *bad, (tick, [3, 4]), (tick + 2, [5, 6]), None])
                seen = []
                live = self.live(radio, lambda frame, idx: seen.append(frame))
                live._run()
                status = self.read_session()
                self.assertEqual(status["status"], "complete")
                self.assertFalse(status["rx_contiguous"])
                stats = status["stats"]
                self.assert_balance(stats)
                self.assertEqual(stats[counter], 1)
                if counter == "hardware_overflows":
                    self.assertEqual(stats["sequence_errors"], 1)
                self.assertEqual(stats["discarded_partial_samples"], 2)
                np.testing.assert_array_equal(seen, [[3, 4, 5, 6]])
                self.assertEqual(radio.commands, ["start", "stop"])

    def test_segment_recording_guard_and_ticks(self):
        self.cfg.overflow_guard_hw_samples = 3
        self.install([(10, [1, 2, 3, 4, 9]), (None, [9], "overflow"), (40, [9, 9]),
                      (42, [9, 5, 6]), (45, [7, 8, 9]), (90, [11, 12, 13, 14, 15])])
        progress = []
        result = rx.N310Recorder(self.cfg).record(1.5, self.dat, on_progress=progress.append)
        self.assertEqual(progress, [1/3, 2/3, 1.0])
        self.assertEqual(result.actual_hw_rate, 8)
        self.assertEqual(result.overflow_at_segment, [1])
        self.assertEqual(result.overflow_count, 1)
        self.assertEqual(result.complete_segments, 3)
        self.assertEqual(result.dropped_hw_samples, 6)
        np.testing.assert_array_equal(rx.load_dat_matlab(self.dat), [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14])
        self.assertEqual(self.read_session(Path(result.overflow_meta_path))["discarded_partial_hw_samples"], 2)
        status = self.read_session(self.dat.with_suffix(".dat.json"))
        self.assertEqual(status["segment_ticks"], [10, 43, 90])
        self.assertEqual(status["last_rx_sample_tick"], 93)
        self.assertEqual(status["stats"]["timestamp_gaps"], 1)
        self.assertFalse(status["rx_contiguous"])
        with self.assertRaises(FileExistsError):
            rx.N310Recorder(self.cfg).record(1, self.dat)

    def test_live_uses_measured_clock_even_when_sample_ticks_round_to_continuous(self):
        # A one-master-tick overlap at 4x decimation is invisible at the requested 2x.
        radio = self.install([(100, [1, 2]), (101.75, [3, 4]), (103.75, [5, 6]), None])
        dev = radio.usrp.MultiUSRP.return_value
        dev.get_master_clock_rate.return_value = 32
        seen = []
        self.live(radio, lambda frame, idx: seen.append(frame))._run()
        stats = self.read_session()["stats"]
        self.assertEqual(stats["timestamp_gaps"], 1)
        self.assertEqual(stats["discarded_partial_samples"], 2)
        self.assertEqual((stats["first_tick"], stats["expected_tick"]), (100, 106))
        np.testing.assert_array_equal(seen, [[3, 4, 5, 6]])
        dev.get_master_clock_rate.assert_called_once_with()
        dev.get_rx_rate.assert_called_once_with(0)

    def test_strict_recording_does_not_publish_discontinuous_data(self):
        for index, bad in enumerate([(3, [3, 4]), (1, [3, 4]), (None, [3, 4]),
                                     (2, [3, 4], "sequence"), (None, [], "overflow")]):
            with self.subTest(packet=bad):
                radio = self.install([(0, [1, 2]), bad])
                path = self.dat.with_name(f"{index}.dat")
                with self.assertRaises(RuntimeError):
                    rx.N310Recorder(self.cfg).record(0.5, path, strict=True)
                self.assertEqual(radio.commands, ["start", "stop"])
                self.assertFalse(path.exists())
                self.assertEqual(self.read_session(path.with_suffix(".dat.json"))["status"], "failed")

    def test_slow_callback_does_not_block_rx_and_queue_drains(self):
        entered, release = threading.Event(), threading.Event()
        received = []

        def packets():
            yield 0, [0] * 4
            self.assertTrue(entered.wait(3))
            for i in range(1, 5):
                yield i * 4, [i] * 4
            yield None

        def slow(frame, index):
            entered.set()
            self.assertTrue(release.wait(5))
            received.append((index, frame, threading.current_thread()))

        radio = self.install(packets())
        errors = []
        live = self.live(radio, slow, errors.append)
        live.start()
        try:
            self.assertTrue(entered.wait(3))
            with self.assertRaises(RuntimeError):
                live.start()
            self.assertTrue(radio.stopped.wait(3), "接收线程被慢回调阻塞")
            stats = live.stats()
            self.assert_balance(stats)
            self.assertEqual((stats["queued_frames"], stats["in_flight"]), (2, 1))
            self.assertEqual(stats["dropped_frame_indices"], [3, 4])
        finally:
            release.set()
            stats = live.stop()
        self.assert_balance(stats)
        self.assertEqual(errors, [])
        self.assertEqual(stats["completed_frames"], 3)
        self.assertEqual([index for index, _, _ in received], [0, 1, 2])
        for index, frame, worker in received:
            self.assertIsNot(worker, radio.rx_thread)
            np.testing.assert_array_equal(frame, [index] * 4)
        self.assertEqual(self.read_session()["stats"], stats)
        self.assertEqual(live.dropped_segments, 2)

    def test_rx_failure_stops_worker_and_allows_restart(self):
        errors, results = [], []
        radio = self.install([RuntimeError("recv")])
        live = self.live(radio, lambda frame, idx: results.append(idx), errors.append)
        live.start()
        self.assertTrue(radio.stopped.wait(3))
        live.stop()
        self.assertEqual([str(e) for e in errors], ["recv"])
        self.assertFalse(live._worker.is_alive())
        self.assertEqual(self.read_session()["status"], "failed")
        radio.commands.clear()
        radio.stopped.clear()
        radio.packets = iter([(4, [1, 2, 3, 4]), None])
        live.start()
        self.assertTrue(radio.stopped.wait(3))
        live.stop()
        self.assertIsNone(live.error)
        self.assertEqual(results, [0])

    def test_callback_failure_cancels_pending_and_reports_once(self):
        radio = self.install([(0, [1] * 8), None])
        errors = []

        def fail(frame, index):
            self.assertTrue(radio.stopped.wait(3))
            raise RuntimeError("predict")

        def notify(exc):
            errors.append(str(exc))
            live.stop()

        live = self.live(radio, fail, notify)
        live.start()
        self.assertTrue(radio.stopped.wait(3))
        stats = live.stop()
        self.assert_balance(stats)
        self.assertEqual(errors, ["predict"])
        self.assertEqual((stats["failed_frames"], stats["cancelled_frames"]), (1, 1))
        self.assertEqual(self.read_session()["status"], "failed")

    def test_hardware_pipeline_resamples_before_inference(self):
        cfg = IQPreprocessConfig(segment_length=125 / 60e6, n_fft=32, freq_size=32,
                                 time_size=16, crop_size=16)
        signal = np.arange(128, dtype=np.complex64)
        radio = self.install([(0, [9] * 64), (None, [], "overflow"),
                              (512, signal[:64]), (576, signal[64:]), None], 61.44e6)
        results = []
        detector = Mock()
        detector.predict.return_value = "ok"
        pipeline = rt.RealtimeS3RPipeline(detector, cfg, lambda pred, ms: results.append(pred))
        source = rt.UHDReceiver(rt.USRPConfig(preprocess=cfg, overflow_guard_hw_samples=0),
                                pipeline, metadata_path=self.path)
        radio.stop = source._stop
        pipeline.start()
        source._run()
        stats = pipeline.stop()
        self.assert_balance(stats)
        self.assertEqual(results, ["ok"])
        self.assertEqual(stats["hardware_overflows"], 1)
        self.assertEqual(stats["discarded_partial_samples"], 64)
        expected = iq_to_zscore_spectrogram(rx.resample_hw_to_60mhz(signal), cfg)
        np.testing.assert_array_equal(detector.predict.call_args.args[0], expected)
        status = self.read_session()
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["actual"]["rx_rate_hz"], 61.44e6)
        self.assertEqual(status["sample_rate_hz"], 60e6)
        self.assertEqual(status["stats"], stats)

    def test_inference_failure_is_counted(self):
        radio = self.install([(0, [1] * 128), None], 61.44e6)
        cfg = IQPreprocessConfig(segment_length=125 / 60e6)
        results = []
        pipeline = rt.RealtimeS3RPipeline(None, cfg, lambda pred, ms: results.append((str(pred), ms)))
        source = rt.UHDReceiver(rt.USRPConfig(preprocess=cfg), pipeline, metadata_path=self.path)
        radio.stop = source._stop
        with patch.object(rt, "iq_to_zscore_spectrogram", side_effect=ValueError("fixture")):
            pipeline.start()
            source._run()
        status = self.read_session()
        self.assertEqual(status["status"], "failed")
        self.assertEqual(results, [("fixture", -1.0)])
        self.assertEqual(status["stats"]["failed_frames"], 1)
        self.assert_balance(status["stats"])

    def test_result_callback_failure_does_not_kill_the_worker(self):
        cfg = IQPreprocessConfig(sample_rate=80, segment_length=0.05)
        detector = Mock()
        detector.predict.return_value = "ok"
        notify = Mock(side_effect=[ValueError("callback"), None])
        pipe = rt.RealtimeS3RPipeline(detector, cfg, notify)
        with patch.object(rt, "iq_to_zscore_spectrogram", return_value=np.zeros((2, 8, 8))):
            pipe.start()
            pipe.push_iq(np.arange(8, dtype=np.complex64))
            stats = pipe.stop()
        self.assertEqual(notify.call_count, 2)
        self.assertEqual([c.args[0] for c in notify.call_args_list], ["ok", "ok"])
        self.assertEqual((stats["failed_frames"], stats["completed_frames"], stats["queued_frames"]),
                         (1, 1, 0))
        self.assert_balance(stats)

    def test_slot_ownership_and_stop_snapshot(self):
        ring = rt.transport.FrameRing(2, queue_size=1)
        with self.assertRaises(ValueError):
            ring.allocate_slots(0)
        ring.push([1, 2])
        with ring.acquire(wait=False) as (index, borrowed):
            self.assertEqual(index, 0)
            self.assertFalse(borrowed.flags.writeable)
            ring.push([3, 4, 5, 6, 7])
            ring.close()
            stats = ring.stats()
            self.assertEqual((stats["queued_at_stop"], stats["in_flight_at_stop"]), (1, 1))
            self.assertEqual(stats["discarded_partial_samples"], 1)
            self.assertEqual(stats["dropped_frame_indices"], [2])
            np.testing.assert_array_equal(borrowed, [1, 2])
        with ring.acquire() as (index, retained):
            self.assertEqual(index, 1)
            np.testing.assert_array_equal(retained, [3, 4])
        self.assert_balance(ring.stats())

    def test_replay_rejects_internal_gap_across_model_frame(self):
        self.cfg.segment_sec = 0.25
        self.install([(0, [1, 2]), (9, [3, 4])])
        rx.N310Recorder(self.cfg).record(0.5, self.dat)
        model = IQPreprocessConfig(sample_rate=8, segment_length=0.5)
        replay = rt.DatReplayer(self.dat, rt.RealtimeS3RPipeline(None, model))
        with self.assertRaisesRegex(ValueError, "断点"):
            replay.start()
        # Older recordings have only the overflow sidecar.
        self.dat.with_suffix(".dat.json").rename(self.path)
        with self.assertRaisesRegex(ValueError, "断点"):
            replay.start()

    def test_dat_replay_resets_tail_and_rejects_invalid_files(self):
        cfg = IQPreprocessConfig(sample_rate=80, segment_length=0.05)
        pipeline = rt.RealtimeS3RPipeline(None, cfg)
        replay = rt.DatReplayer(self.dat, pipeline, realtime_pacing=False)
        for bad in (b"", b"123", bytes(8), bytes(33)):
            self.dat.write_bytes(bad)
            with self.assertRaises(ValueError):
                replay.start()
        data = np.arange(7, dtype="<c8")
        data.tofile(self.dat)
        reset = pipeline.reset_partial
        tails = []

        def two_passes():
            tails.append(reset())
            if len(tails) == 2:
                replay.stop()

        with patch.object(pipeline, "reset_partial", two_passes):
            replay._run()
        self.assertEqual(tails, [3, 3])
        np.testing.assert_array_equal(pipeline._segment_q, [data[:4], data[:4]])
        self.assert_balance(pipeline.stats())
