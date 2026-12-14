"""Exercise callbacks without creating Tk windows, opening devices or loading weights."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from usrp_detector import drone_rf_station_app as station, usrp_realtime_app as realtime
from usrp_detector.inference import Classification


class GuiStreamTest(unittest.TestCase):
    def test_retry_skips_failed_session(self):
        with TemporaryDirectory() as folder:
            (Path(folder) / "0.dat").touch()
            (Path(folder) / "1.dat.json").touch()
            self.assertEqual(station.DroneRFStationApp._next_index(folder), 2)

    def run_station(self, modern):
        app = station.DroneRFStationApp.__new__(station.DroneRFStationApp)
        app.root = Mock()
        app.log_text = Mock()
        app.live_stat = Mock()
        app.model_btn = Mock()
        app.btn_live = Mock()
        app.status = Mock()
        app._record_running = app._live_running = False
        app.save_dir_var = Mock()
        app.detector = Mock()
        app.detector.predict.return_value = Classification(1, "Q", 0.75)
        app._n310_cfg = station.N310Config
        transport = Mock() if modern else None
        stats = {"dropped_frame_indices": [3]} if modern else None
        if modern:
            transport.session_path.return_value = "session.json"
            transport.stats_line.return_value = "输入 4，完成 3"

        class Stream:
            def __init__(self, cfg, segment_sec, on_segment_60, on_error, **kwargs):
                self.on_segment = on_segment_60
                self.options = kwargs
                if modern:
                    self.metadata_path = kwargs["metadata_path"]

            def start(self):
                pass

            def stop(self):
                # Simulate the final in-flight completion during join.
                frame = np.zeros(4, np.complex64)
                worker = Thread(target=self.on_segment, args=(frame, 2))
                worker.start()
                worker.join(2)
                if worker.is_alive():
                    raise RuntimeError("worker blocked on UI")
                return stats

        with patch.object(station, "HAS_UHD", True), patch.object(station, "N310LiveStream", Stream), \
                patch.object(station.n310, "transport", transport, create=True), \
                patch.object(station, "iq_to_zscore_spectrogram", side_effect=lambda x: x):
            app._toggle_live()
            self.assertEqual("metadata_path" in app.live_stream.options, modern)
            app.root.reset_mock()
            app._stop_live()
        app.root.after.assert_not_called()
        self.assertEqual(app._infer_stats, {"total": 1, "known": 0, "unknown": 0})
        output = "".join(call.args[1] for call in app.log_text.insert.call_args_list)
        self.assertIn("#2 [闭集] Q", output)
        self.assertEqual("会话记录 session.json" in output, modern)
        self.assertEqual("丢弃序号 [3]" in output, modern)

    def test_station_stop_and_stats(self):
        for modern in (True, False):
            with self.subTest(modern=modern):
                self.run_station(modern)

    def test_replay_stop_drains_results(self):
        app = realtime.USRPRealtimeApp.__new__(realtime.USRPRealtimeApp)
        app._events = deque()
        app.status = app.result = app.model_btn = app.start_btn = Mock()
        app.source = SimpleNamespace(stop=lambda: None, metadata_path="record.json")
        app.pipeline = Mock()

        def finish():
            app._events.append((SimpleNamespace(is_known=False, class_name="unknown", min_margin=-0.2), 1))
            return {"dropped_frame_indices": [2]}

        app.pipeline.stop.side_effect = finish
        with patch.object(realtime.rt, "transport", SimpleNamespace(stats_line=lambda stats: "统计"), create=True):
            app._stop_run()
        output = "".join(call.args[1] for call in app.result.insert.call_args_list)
        for token in ("[未知]", "统计", "丢弃序号 [2]", "会话记录 record.json"):
            self.assertIn(token, output)
