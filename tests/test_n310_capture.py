"""离线验证 N310 采集到模型输入的数值链路，不查找或连接设备。"""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from usrp_detector import n310_stream as rx
from usrp_detector.iq_preprocess import iq_to_zscore_spectrogram


class OfflineCapture(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(TemporaryDirectory())) / "tone.dat"
        self.cfg = rx.N310Config(warmup_frames=1)

        # 有 PyUHD 时保留实际时间戳、调谐参数和流命令，仅替换设备与只读元数据。
        api = rx.uhd
        if api is None:
            api = Mock()
            api.types.TimeSpec.from_ticks.side_effect = (
                lambda tick, rate: SimpleNamespace(to_ticks=lambda hz: tick)
            )
            api.usrp.StreamArgs.side_effect = (
                lambda cpu, wire: SimpleNamespace(cpu_format=cpu, otw_format=wire)
            )
            stack.enter_context(patch.multiple(rx, HAS_UHD=True, uhd=api))
        self.types = api.types
        stack.enter_context(patch.object(api.types, "RXMetadata", SimpleNamespace))
        self.commands = stack.enter_context(patch.object(api.types, "StreamCMD", wraps=api.types.StreamCMD))
        self.radio = stack.enter_context(patch.object(api.usrp, "MultiUSRP")).return_value
        self.radio.get_master_clock_rate.return_value = self.cfg.master_clock_rate
        self.radio.get_rx_rate.return_value = self.cfg.hw_sample_rate
        self.radio.get_rx_freq.return_value = self.cfg.centre_freq
        self.radio.get_rx_gain.return_value = self.cfg.gain
        self.radio.get_rx_antenna.return_value = self.cfg.antenna
        self.stream = self.radio.get_rx_stream.return_value
        self.stream.get_max_num_samps.return_value = 8192

    def test_tone_recording_and_model_input(self):
        # 61.44 MS/s 下 2048 个采样点含 125 个周期，重采样后每 16 点一个周期。
        self.assertEqual(self.cfg.resample_ratio(), (125, 128))
        period = 0.5 * np.exp(2j * np.pi * np.arange(2048) * 125 / 2048)
        samples = np.tile(period.astype(np.complex64), 1500)
        pos = 0

        def receive(block, md, timeout=0.5):
            nonlocal pos
            if self.stream.issue_stream_cmd.call_count == 2:
                return 0  # 停流后的排空
            self.assertEqual(self.stream.issue_stream_cmd.call_count, 1)
            md.error_code = self.types.RXMetadataErrorCode.none
            md.has_time_spec = True
            warmup = self.stream.recv.call_count == 1
            tick = 0 if warmup else len(block) + pos
            md.time_spec = self.types.TimeSpec.from_ticks(tick, self.cfg.hw_sample_rate)
            if warmup:
                block.fill(0)
                return len(block)
            count = min(7901, len(samples) - pos)  # 非整除，末包不满
            self.assertGreater(count, 0, "合成信号耗尽，仍未输出完整片段")
            block[:count] = samples[pos:pos + count]
            pos += count
            return count

        self.stream.recv.side_effect = receive
        result = rx.N310Recorder(self.cfg).record(0.05, str(self.path), segment_sec=0.05)
        self.assertEqual(pos, 3_072_000)
        self.assertEqual(result.complete_segments, 1)
        self.assertEqual(result.dropped_hw_samples, 0)
        args = self.radio.get_rx_stream.call_args.args[0]
        self.assertEqual((args.cpu_format, args.otw_format, args.channels), ("fc32", "sc16", [0]))
        mode = self.types.StreamMode
        self.assertEqual(self.commands.call_args_list, [call(mode.start_cont), call(mode.stop_cont)])
        start, stop = self.stream.issue_stream_cmd.call_args_list
        self.assertTrue(start.args[0].stream_now)

        self.assertEqual(self.path.stat().st_size, 24_000_000)
        iq = rx.load_dat_matlab(str(self.path))
        self.assertEqual(iq.shape, (3_000_000,))
        np.testing.assert_array_equal(iq, result.iq_60)
        np.testing.assert_array_equal(np.fromfile(self.path, dtype="<c8"), iq)
        # 跳过两端的滤波瞬态，检查幅度、相位及频率。
        idx = np.arange(128, len(iq) - 128, 101)
        expected = 0.5 * np.exp(2j * np.pi * (idx % 16) / 16)
        np.testing.assert_allclose(iq[idx], expected, atol=2e-3)
        freq, _, db = rx.display_spectrogram_db(iq[:32768])
        self.assertEqual(freq[db.mean(axis=1).argmax()], 3_750_000)
        features = iq_to_zscore_spectrogram(iq)
        self.assertEqual(features.shape, (2, 320, 512))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())
        magnitude = np.hypot(*features)
        self.assertAlmostEqual(float(magnitude.mean()), 1.0, places=3)
        self.assertEqual(magnitude.mean(axis=1).argmax(), 192)

    def test_rate_mismatch_rejected_before_streaming(self):
        self.radio.get_rx_rate.return_value = 62_500_000
        self.stream.recv.side_effect = AssertionError("采样率不匹配时不应接收数据")
        with self.assertRaisesRegex(RuntimeError, "rate|采样率"):
            rx.N310Recorder(self.cfg).record(0.05, str(self.path))
        self.stream.issue_stream_cmd.assert_not_called()
        self.assertFalse(self.path.exists())
