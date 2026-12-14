"""
USRP 实时检测管线：IQ 采集 → STFT+Z-score → S3R 开放集推断。

模式:
  - uhd   : PyUHD 直连 USRP（需安装 UHD + Python 绑定）
  - dat   : 循环回放 .dat 文件（无硬件时调试）

用法:
  python usrp_detector/usrp_realtime_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Protocol

import numpy as np

if __package__ in (None, ''):
    _pkg = os.path.dirname(os.path.abspath(__file__))
    _root = os.path.dirname(_pkg)
    for p in (_root, _pkg):
        if p not in sys.path:
            sys.path.insert(0, p)

if __package__:
    from . import station_stream as transport
    from .iq_preprocess import DEFAULT_PREPROCESS, IQPreprocessConfig, iq_to_zscore_spectrogram
    from .n310_stream import ResampleSegmenter
else:
    import station_stream as transport
    from iq_preprocess import DEFAULT_PREPROCESS, IQPreprocessConfig, iq_to_zscore_spectrogram
    from n310_stream import ResampleSegmenter

IQRingBuffer = transport.IQRingBuffer

try:
    import uhd  # type: ignore
    _HAS_UHD = True
except ImportError:
    uhd = None
    _HAS_UHD = False


@dataclass
class USRPConfig:
    """USRP N310 默认参数（千兆/万兆网口，与训练 60 MS/s、2.4375 GHz 对齐）。"""

    device_type: str = 'n3xx'  # UHD 发现类型；product 才是 n310
    addr: str = '192.168.20.2'  # SFP+1 万兆口；千兆口为 192.168.10.2
    device_args: str = ''
    rx_channel: int = 0
    rx_subdev_spec: str = 'A:0'
    sample_rate: float = 60e6          # 输出/训练采样率（重采样后）
    master_clock_rate: float = 122.88e6
    decim_factor: int = 2              # 硬件 DDC 抽取：122.88/2 = 61.44 MS/s
    centre_freq: float = 2.4375e9
    gain: float = 50.0
    antenna: str = 'TX/RX'
    # 适配系统 MTU=1500：1472；队列加大。MTU 到 9000 时可改回 8000。
    recv_frame_size: int = 1472
    num_recv_frames: int = 2048
    preprocess: IQPreprocessConfig = DEFAULT_PREPROCESS
    overflow_guard_hw_samples: int = 8192
    warmup_frames: int = 0

    @property
    def hw_sample_rate(self) -> float:
        """N310 实际硬件采样率（主时钟/decim）；60 MHz 无法由 N310 直接抽取得到。"""
        return self.master_clock_rate / self.decim_factor

    def resample_ratio(self) -> tuple[int, int]:
        """硬件率 → sample_rate 的精确有理重采样比 (P, Q)。"""
        frac = Fraction(
            int(round(self.sample_rate * self.decim_factor)),
            int(round(self.master_clock_rate)),
        )
        return frac.numerator, frac.denominator

    def transport_tuning(self) -> str:
        """拼接万兆/USB 网口传输调优参数（供默认 device_args 使用）。"""
        parts = []
        if self.recv_frame_size and self.recv_frame_size > 0:
            parts.append(f'recv_frame_size={int(self.recv_frame_size)}')
        if self.num_recv_frames and self.num_recv_frames > 0:
            parts.append(f'num_recv_frames={int(self.num_recv_frames)}')
        return (',' + ','.join(parts)) if parts else ''

    def resolve_device_args(self) -> str:
        if self.device_args.strip():
            return self.device_args.strip()
        mcr = f',master_clock_rate={self.master_clock_rate:.0f}'
        return f'type={self.device_type},addr={self.addr}{mcr}{self.transport_tuning()}'


N310_DEFAULT = USRPConfig()


def load_iq_dat(path: str) -> np.ndarray:
    """读取 MATLAB Receiver_N310_base.m 或同格式 float32 I/Q 交错 .dat。"""
    data = np.fromfile(path, dtype='<f4')
    data = data[: len(data) // 2 * 2]
    iq = data.reshape(-1, 2)
    return iq[:, 0] + 1j * iq[:, 1]


class Detector(Protocol):
    """S3R 和分类器共用的推理入口，运行时不导入模型依赖。"""

    def predict(self, spec: np.ndarray) -> object: ...


class RealtimeS3RPipeline:
    """Single-consumer inference. Counters include the pre-drain stop snapshot."""

    def __init__(
        self,
        detector: Detector,
        preprocess: IQPreprocessConfig = DEFAULT_PREPROCESS,
        on_result: Callable[[object, float], None] | None = None,
    ):
        self.detector = detector
        self.preprocess = preprocess
        self.on_result = on_result
        self._thread = None
        self._segmenter = None
        self._ring = transport.FrameRing(preprocess.samples_per_segment)

    @property
    def _segment_q(self):
        return self._ring.pending()

    def _enqueue_segment(self, iq_seg):
        return self._ring.offer_owned(iq_seg)

    def stats(self):
        return self._ring.stats()

    def _set_hardware_input(self, segmenter):
        self._ring.allocate_slots(segmenter.hw_need)
        self._segmenter = segmenter

    def _infer(self, index, iq_seg):
        t0 = time.perf_counter()
        try:
            if self._segmenter is not None:
                iq_seg = self._segmenter.convert(iq_seg)
            spec = iq_to_zscore_spectrogram(iq_seg, self.preprocess)
            pred = self.detector.predict(spec)
        except Exception as exc:
            if self.on_result:
                self.on_result(exc, -1.0)
            raise
        if self.on_result:
            self.on_result(pred, (time.perf_counter() - t0) * 1000)

    @staticmethod
    def _notify_error(exc):
        # An exception from on_result itself must not re-enter the same callback.
        print(f'[实时推断] 错误: {exc}', file=sys.stderr)

    def push_iq(self, chunk):
        self._ring.push(chunk)

    def reset_partial(self):
        return self._ring.reset_partial()

    def start(self):
        if self._thread is not None:
            if self._thread.is_alive():
                raise RuntimeError('推理管线仍在运行')
            self._ring = transport.FrameRing(self.preprocess.samples_per_segment)
            self._segmenter = None
        self._thread = threading.Thread(target=self._ring.consume, args=(self._infer, self._notify_error),
                                        name='station-inference', daemon=True)
        self._thread.start()

    def stop(self):
        self._ring.close()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join()
        return self.stats()


class _Source:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self._stop = threading.Event()
        self._thread = None
        self.error = None

    def _background(self):
        try:
            self._run()
        except Exception as exc:
            self.error = exc.with_traceback(None)
            print(f'[信源] {exc}', file=sys.stderr)
        finally:
            self.pipeline.stop()

    def start(self):
        if self._thread is not None:
            if self._thread.is_alive():
                raise RuntimeError('信源仍在运行')
            self.error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._background, name='station-RX', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if threading.current_thread() is self.pipeline._thread:
            return self.pipeline.stats()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join()
        return self.pipeline.stop()


class UHDReceiver(_Source):
    """接收线程只写硬件帧，推理线程依次完成重采样、预处理和模型调用。"""

    def __init__(self, usrp_cfg: USRPConfig, pipeline: RealtimeS3RPipeline, *, metadata_path=None):
        if not _HAS_UHD:
            raise RuntimeError('未安装 PyUHD。请安装 UHD 并确保 import uhd 可用。')
        super().__init__(pipeline)
        self.cfg = usrp_cfg
        self._metadata_path = metadata_path
        self.metadata_path = metadata_path or transport.session_path('realtime')

    def start(self):
        if self._thread is not None and not self._thread.is_alive() and not self._metadata_path:
            self.metadata_path = transport.session_path('realtime')
        super().start()

    def _run(self):
        rate = self.cfg.hw_sample_rate
        model = self.pipeline.preprocess
        session = transport.Session(self.metadata_path, 'realtime', self.cfg, rate, model.sample_rate)
        try:
            if self.cfg.sample_rate != model.sample_rate:
                raise ValueError('重采样输出速率与模型输入不符')
            p, q = self.cfg.resample_ratio()
            segmenter = ResampleSegmenter(model.segment_length, output_rate=model.sample_rate,
                                         resample_p=p, resample_q=q)
            self.pipeline._set_hardware_input(segmenter)
            session.data.update(segment_samples=segmenter.seg_out, raw_segment_samples=segmenter.hw_need,
                                warmup_packets=self.cfg.warmup_frames, resample_up=p, resample_down=q)
            opened = transport.open_stream(uhd, self.cfg, rate)
            actual = session.readback(opened)
            transport.receive_live(uhd, opened, actual, self.pipeline._ring, self._stop,
                                   self.cfg.warmup_frames,
                                   guard_samples=max(0, self.cfg.overflow_guard_hw_samples))
        except Exception as exc:
            session.write('failed', error=str(exc), stats=self.pipeline.stop())
            raise
        stats = self.pipeline.stop()
        if stats['failed_frames']:
            session.write('failed', stats=stats, error='inference failed for one or more frames')
        else:
            session.write('complete', stats=stats)


class DatReplayer(_Source):
    """Replay complete I/Q pairs. Never carry the tail over to the next pass."""

    def __init__(self, dat_path: str, pipeline: RealtimeS3RPipeline, *, realtime_pacing: bool = True):
        super().__init__(pipeline)
        self.dat_path = dat_path
        self.realtime_pacing = realtime_pacing

    def _validate_file(self):
        size = os.path.getsize(self.dat_path)
        if size % 8 or size < 8 * self.pipeline.preprocess.samples_per_segment:
            raise ValueError('DAT 需要至少一个完整片段，且须为 float32 小端 I/Q 交错数据')
        # A shorter recording window can conceal a discontinuity inside a model frame.
        path = Path(self.dat_path)
        session = path.with_suffix(path.suffix + '.json')
        legacy = path.with_suffix('.overflow.json')
        model = self.pipeline.preprocess
        if session.is_file():
            info = json.loads(session.read_text(encoding='utf-8'))
            if info.get('mode') != 'record':
                return
            if info['status'] != 'complete' or info['sample_rate_hz'] != model.sample_rate:
                raise ValueError('录制未完成或 DAT 采样率与模型不符')
            if info['rx_contiguous']:
                return
            recorded = info['segment_samples']
        elif legacy.is_file():
            info = json.loads(legacy.read_text(encoding='utf-8'))
            recorded = round(info['segment_sec'] * model.sample_rate)
        else:
            return
        if recorded % model.samples_per_segment:
            raise ValueError('录制含时间断点，请使用与录制段长对齐的模型片段')

    def start(self):
        self._validate_file()
        super().start()

    def _run(self):
        self._validate_file()
        iq = np.memmap(self.dat_path, mode='r', dtype='<c8')
        size = self.pipeline.preprocess.samples_per_segment
        chunk = max(1, size // 10)
        period = 1.0 / self.pipeline.preprocess.sample_rate
        due = time.perf_counter()
        while not self._stop.is_set():
            for pos in range(0, len(iq), chunk):
                part = iq[pos:pos + chunk]
                if self.realtime_pacing:
                    due += len(part) * period
                    if self._stop.wait(max(0., due - time.perf_counter())):
                        break
                if self._stop.is_set():
                    break
                self.pipeline.push_iq(part)
            self.pipeline.reset_partial()
