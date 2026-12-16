"""
USRP N310 采集流（对齐 MATLAB Receiver_N310_base.m）。

硬件: 122.88 MHz / 2 = 61.44 MHz
重采样: resample_poly(·, 125, 128) → 精确 60 MHz
存盘: float32 小端 I/Q 交错 .dat
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Iterator

import numpy as np
from scipy.signal import resample_poly, spectrogram

if __package__ in (None, ''):
    _pkg = os.path.dirname(os.path.abspath(__file__))
    _root = os.path.dirname(_pkg)
    for p in (_root, _pkg):
        if p not in sys.path:
            sys.path.insert(0, p)

if __package__:
    from . import station_stream as transport
else:
    import station_stream as transport

try:
    import uhd  # type: ignore
    HAS_UHD = True
except ImportError:
    uhd = None
    HAS_UHD = False

# MATLAB Receiver_N310_base.m
FS_60 = 60e6
MASTER_CLOCK = 122.88e6
DECIM = 2
HW_RATE = MASTER_CLOCK / DECIM
RESAMPLE_P = 125
RESAMPLE_Q = 128
DEFAULT_CENTER = 2.4375e9
DEFAULT_GAIN = 50.0
DEFAULT_ADDR = '192.168.20.2'  # SFP+1 万兆口；千兆口为 192.168.10.2
DEFAULT_DECIM = 2
STFT_WINDOW = 1024
STFT_HOP = 512

# N310 @ 122.88 MHz 主时钟：decim → 硬件采样率（输出仍重采样至 60 MHz 供模型使用）
HW_RATE_PRESETS: tuple[tuple[str, int], ...] = (
    ('61.44', 2),   # 默认，对齐 MATLAB；约 2 Gbps，需万兆网
    ('30.72', 4),   # 净载荷约 0.98 Gbps，需预留传输开销
    ('15.36', 8),
    ('7.68', 16),
)


@dataclass
class N310Config:
    addr: str = DEFAULT_ADDR
    device_args: str = ''
    centre_freq: float = DEFAULT_CENTER
    gain: float = DEFAULT_GAIN
    antenna: str = 'TX/RX'
    rx_channel: int = 0
    rx_subdev_spec: str = 'A:0'
    master_clock_rate: float = MASTER_CLOCK
    decim_factor: int = DEFAULT_DECIM
    output_sample_rate: float = FS_60
    warmup_frames: int = 50
    # 传输调优：帧长须 ≤ 主机实际 MTU。当前 USB 网卡系统 MTU 常卡在 1500，
    # 用 1472（1500−IP/UDP 头）避免 UHD 请求 8000 再被砍；队列仍加大吸抖动。
    # MTU 若真正到 9000，可改回 8000；设为 0 可关闭对应参数。
    recv_frame_size: int = 1472
    num_recv_frames: int = 2048
    # overflow：丢失样点已不在缓冲；带 O 标志的块紧邻时间断裂 → 默认整块丢弃
    drop_overflow_chunks: bool = True
    # overflow 后再额外丢弃的硬件样点数，冲掉段边界脏数据
    overflow_guard_hw_samples: int = 8192
    # 检测/存盘切片长度；保证每段内部时间连续（overflow 时丢弃未凑满半段）
    segment_sec: float = 0.05

    def __post_init__(self):
        if self.decim_factor < 1:
            raise ValueError('decim_factor 须 >= 1')
        if self.segment_sec <= 0:
            raise ValueError('segment_sec 须 > 0')

    @property
    def hw_sample_rate(self) -> float:
        return self.master_clock_rate / self.decim_factor

    def resample_ratio(self) -> tuple[int, int]:
        """硬件 IQ → output_sample_rate 的有理重采样 (P, Q)。"""
        frac = Fraction(
            int(round(self.output_sample_rate * self.decim_factor)),
            int(round(self.master_clock_rate)),
        )
        return frac.numerator, frac.denominator

    @property
    def guard_samples(self) -> int:
        return max(0, int(self.overflow_guard_hw_samples)) if self.drop_overflow_chunks else 0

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
        # UHD 发现字段是 type=n3xx（product=n310）；写 type=n310 会导致 No devices found
        # master_clock_rate 必须在构建设备时传入，否则 N310 常落在 125 MHz → 62.5 MS/s
        mcr = f',master_clock_rate={self.master_clock_rate:.0f}'
        return f'type=n3xx,addr={self.addr}{mcr}{self.transport_tuning()}'


def decim_for_hw_rate_mhz(hw_mhz: float) -> int:
    """根据硬件采样率 (MHz) 反查 decim，须为预设之一。"""
    for label, decim in HW_RATE_PRESETS:
        if abs(float(label) - hw_mhz) < 0.01:
            return decim
    decim = int(round(MASTER_CLOCK / (hw_mhz * 1e6)))
    if decim < 1:
        raise ValueError(f'无效硬件采样率 {hw_mhz} MS/s')
    return decim


def hw_samples_for_output(num_out: int, resample_p: int, resample_q: int) -> int:
    """目标输出样点数 → 所需硬件样点数。"""
    return int(np.ceil(num_out * resample_q / resample_p))


def hw_samples_for_60mhz(num_60: int) -> int:
    """兼容旧接口：默认 decim=2 时 60 MHz 样点数 → 硬件样点数。"""
    return hw_samples_for_output(num_60, RESAMPLE_P, RESAMPLE_Q)


def resample_hw_to_output(
    iq_hw: np.ndarray,
    resample_p: int,
    resample_q: int,
    num_out: int | None = None,
) -> np.ndarray:
    """硬件 IQ → 目标输出采样率。"""
    out = resample_poly(np.asarray(iq_hw, dtype=np.complex128), resample_p, resample_q)
    out = out.astype(np.complex64)
    if num_out is not None:
        out = out[:num_out]
    return out


def resample_hw_to_60mhz(iq_hw: np.ndarray, num_60: int | None = None) -> np.ndarray:
    """61.44 MHz IQ → 60 MHz（有理重采样 125/128）。"""
    return resample_hw_to_output(iq_hw, RESAMPLE_P, RESAMPLE_Q, num_60)


def save_dat_matlab(iq_60: np.ndarray, path: str) -> None:
    """保存为 MATLAB fwrite interleaved float32 小端 .dat。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    np.asarray(iq_60, dtype='<c8').tofile(path)


def load_dat_matlab(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype='<f4')
    data = data[: len(data) // 2 * 2]
    iq = data.reshape(-1, 2)
    return iq[:, 0] + 1j * iq[:, 1]


def signal_quality(iq: np.ndarray) -> dict:
    amp = np.abs(iq)
    step = max(1, len(amp) // 100_000)
    sample = np.sort(amp[::step])
    p99 = float(sample[max(0, int(0.99 * len(sample)) - 1)])
    mx = float(np.max(amp))
    mn = float(np.mean(amp))
    msg = 'OK'
    if mx >= 1.0:
        msg = '过载/削顶，请降低增益'
    elif mx < 0.1:
        msg = '信号偏弱，可适当提高增益'
    elif mx >= 0.8:
        msg = '接近满幅，可考虑略降增益'
    return {'max': mx, 'p99': p99, 'mean': mn, 'message': msg}


def display_spectrogram_db(
    iq_seg: np.ndarray,
    fs: float = FS_60,
    *,
    window: int = STFT_WINDOW,
    hop: int = STFT_HOP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """复信号幅度谱 dB（对齐 MATLAB spectrogram 可视化）。"""
    iq_seg = np.asarray(iq_seg) - np.mean(iq_seg)
    nperseg = window
    noverlap = window - hop
    f, t, s = spectrogram(
        iq_seg, fs=fs, window=np.hamming(nperseg), nperseg=nperseg,
        noverlap=noverlap, nfft=window, mode='complex', return_onesided=False,
    )
    f = np.fft.fftshift(f)
    s = np.fft.fftshift(s, axes=0)
    mag_db = 20 * np.log10(np.abs(s) + 1e-12)
    return f, t, mag_db


class ResampleSegmenter:
    """硬件 IQ → 凑满一段再重采样。

    不变式：只要在时间断裂（overflow）时调用 clear()，发出的每一段在段内都是连续的。
    段与段之间允许有缺口（被丢掉的半段 / overflow）。
    """

    def __init__(
        self,
        segment_sec: float = 0.05,
        *,
        output_rate: float = FS_60,
        resample_p: int = RESAMPLE_P,
        resample_q: int = RESAMPLE_Q,
    ):
        self.segment_sec = float(segment_sec)
        self.output_rate = output_rate
        self.resample_p = resample_p
        self.resample_q = resample_q
        self.seg_out = int(output_rate * segment_sec)
        self.hw_need = hw_samples_for_output(self.seg_out, resample_p, resample_q)
        if self.hw_need < 1:
            raise ValueError('片段长度不足一个样点')
        self._ring = None
        self.emitted = 0
        self.discarded_partial_hw = 0

    def convert(self, raw: np.ndarray) -> np.ndarray:
        return resample_hw_to_output(raw, self.resample_p, self.resample_q, self.seg_out)

    def push_hw(self, chunk: np.ndarray) -> Iterator[np.ndarray]:
        """同步分段，交出可长期持有的独立数组。实时流直接借用预分配槽。"""
        if chunk is None:
            return
        if self._ring is None:
            self._ring = transport.FrameRing(self.hw_need, queue_size=1)
        data = np.asarray(chunk, dtype=np.complex64).reshape(-1)
        for start in range(0, data.size, self.hw_need):
            self._ring.push(data[start:start + self.hw_need])
            with self._ring.acquire(wait=False, transfer=True) as item:
                if item is None:
                    continue
                self.emitted += 1
            yield item[1]

    def push(self, chunk: np.ndarray) -> list[np.ndarray]:
        return [self.convert(frame) for frame in self.push_hw(chunk)]

    def clear(self) -> int:
        n = self._ring.reset_partial() if self._ring is not None else 0
        self.discarded_partial_hw += n
        return n

    reset_partial = clear

    @property
    def pending_hw(self) -> int:
        return self._ring.pending_samples if self._ring is not None else 0


@dataclass
class RecordResult:
    path: str
    iq_60: np.ndarray
    duration_sec: float
    quality: dict
    overflow_count: int = 0
    actual_hw_rate: float = 0.0
    dropped_hw_samples: int = 0
    overflow_meta_path: str = ''
    # overflow 发生时已完成的连续段数（段边界下标）
    overflow_at_segment: list[int] = field(default_factory=list)
    complete_segments: int = 0
    segment_sec: float = 0.05


class N310Recorder:
    """一次性采集固定时长（类似 MATLAB 2s 录制）。"""

    def __init__(self, cfg: N310Config | None = None):
        if not HAS_UHD:
            raise RuntimeError('未安装 PyUHD (import uhd 失败)')
        self.cfg = cfg or N310Config()

    def record(
        self,
        duration_sec: float,
        save_path: str,
        *,
        on_progress: Callable[[float], None] | None = None,
        segment_sec: float | None = None,
        strict: bool = False,
    ) -> RecordResult:
        """默认保留连续的完整段。strict=True 时任一接收断点使整次录制失败。"""
        p, q = self.cfg.resample_ratio()
        out_rate = self.cfg.output_sample_rate
        seg_sec = float(segment_sec if segment_sec is not None else self.cfg.segment_sec)
        if duration_sec <= 0 or seg_sec <= 0:
            raise ValueError('录制时长和片段时长须大于零')
        n_need = max(1, round(duration_sec / seg_sec))
        segmenter = ResampleSegmenter(seg_sec, output_rate=out_rate, resample_p=p, resample_q=q)
        size = segmenter.hw_need
        save_path = os.fspath(save_path)
        if os.path.exists(save_path) or os.path.exists(save_path + '.json'):
            raise FileExistsError(f'请为本次采集选择新文件名 {save_path}')
        session = transport.Session(save_path + '.json', 'record', self.cfg,
                                    self.cfg.hw_sample_rate, out_rate)
        session.data.update(resample_up=p, resample_down=q, warmup_packets=self.cfg.warmup_frames,
                            capture_file=os.path.basename(save_path), segment_sec=seg_sec,
                            raw_segment_samples=size, segment_samples=segmenter.seg_out, strict=strict)
        rx = transport.RxContinuity()
        overflow_at_seg = []
        segment_ticks = []
        pos = discarded = 0

        def reset_partial():
            nonlocal pos, discarded
            partial = pos % size
            discarded += partial
            pos -= partial
            if rx.hardware_overflows > len(overflow_at_seg):
                overflow_at_seg.append(pos // size)
            if time.monotonic() - last_progress > max(10, 3 * seg_sec):
                raise RuntimeError('长时间未收到完整连续片段，请检查链路和硬件时间戳')

        try:
            # 固定时长录制先收满原始段，停流后再逐段重采样，避免阻塞 recv。
            raw = np.empty(n_need * size, dtype=np.complex64)
            opened = _open_rx_stream(self.cfg)
            clock = session.readback(opened)
            last_progress = time.monotonic()
            with transport.receiving(uhd, opened[1]):
                for chunk in transport.rx_chunks(
                    uhd, opened, clock, rx, reset_partial, warmup=self.cfg.warmup_frames,
                    guard_samples=self.cfg.guard_samples, strict=strict,
                ):
                    take = min(chunk.size, raw.size - pos)
                    raw[pos:pos + take] = chunk[:take]
                    pos += take
                    while len(segment_ticks) < pos // size:
                        # 末包可以跨段，按本包末尾的硬件 tick 反推完整段的起点。
                        remaining = pos - len(segment_ticks) * size + chunk.size - take
                        segment_ticks.append(rx.expected_tick - remaining)
                        last_progress = time.monotonic()
                        if on_progress:
                            on_progress(len(segment_ticks) / n_need)
                    if pos == raw.size:
                        break
            del opened
            iq = np.empty((n_need, segmenter.seg_out), dtype=np.complex64)
            for dest, frame in zip(iq, raw.reshape(n_need, size)):
                dest[:] = segmenter.convert(frame)
            del raw, frame
            iq = iq.reshape(-1)
            quality = signal_quality(iq)
            dropped = discarded + rx.discarded_packet_samples + rx.guard_samples
            stats = dict(discarded_partial_samples=discarded, **rx.stats())
            meta_path = ''
            if rx.has_discontinuity(stats):
                meta_path = os.path.splitext(save_path)[0] + '.overflow.json'
                meta = dict(policy='contiguous_segments_only', segment_sec=seg_sec,
                            complete_segments=n_need, overflow_count=rx.hardware_overflows,
                            dropped_hw_samples=dropped, discarded_partial_hw_samples=discarded,
                            overflow_guard_hw_samples=self.cfg.guard_samples,
                            overflow_at_completed_segment=overflow_at_seg,
                            segment_ticks=segment_ticks, stats=stats)
                with open(meta_path, 'w', encoding='utf-8') as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
            save_dat_matlab(iq, save_path)
            session.write('complete', raw_samples=pos, dat_samples=iq.size, stats=stats,
                          first_rx_sample_tick=segment_ticks[0], segment_ticks=segment_ticks,
                          last_rx_sample_tick=segment_ticks[-1] + size - 1)
            return RecordResult(
                save_path, iq, iq.size / out_rate, quality,
                overflow_count=rx.hardware_overflows, actual_hw_rate=clock.sample_rate,
                dropped_hw_samples=dropped, overflow_meta_path=meta_path,
                overflow_at_segment=overflow_at_seg, complete_segments=n_need, segment_sec=seg_sec,
            )
        except Exception as exc:
            session.write('failed', error=str(exc), raw_samples=pos,
                          stats=dict(discarded_partial_samples=discarded, **rx.stats()))
            raise


class N310LiveStream:
    """RX writes raw slots. A separate worker resamples and invokes the callback."""

    def __init__(
        self,
        cfg: N310Config | None = None,
        *,
        segment_sec: float = 0.05,
        on_segment_60: Callable[[np.ndarray, int], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        metadata_path=None,
    ):
        if not HAS_UHD:
            raise RuntimeError('未安装 PyUHD')
        self.cfg = cfg or N310Config()
        self.segment_sec = segment_sec
        self.on_segment_60 = on_segment_60
        self.on_error = on_error
        self._metadata_path = metadata_path
        self.metadata_path = metadata_path or transport.session_path('live')
        self._stop = threading.Event()
        self._thread = None
        self._worker = None
        self.error = None
        p, q = self.cfg.resample_ratio()
        self._segmenter = ResampleSegmenter(
            segment_sec, output_rate=self.cfg.output_sample_rate, resample_p=p, resample_q=q,
        )
        self._ring = transport.FrameRing(self._segmenter.hw_need)

    def stats(self):
        return self._ring.stats()

    @property
    def dropped_segments(self):
        return self.stats()['dropped_frames']

    def _consume(self, index, frame):
        if self.on_segment_60:
            self.on_segment_60(self._segmenter.convert(frame), index)

    def _failed(self, error):
        if self.error is None:
            # The traceback may otherwise keep the stopped device and its buffers alive.
            self.error = error.with_traceback(None)
        self._stop.set()

    def _run(self):
        session = opened = None
        worker = threading.Thread(target=self._ring.consume, args=(self._consume, self._failed),
                                  kwargs={"fail_fast": True}, name="N310-resample-infer", daemon=True)
        self._worker = worker
        try:
            session = transport.Session(self.metadata_path, 'live', self.cfg,
                                        self.cfg.hw_sample_rate, self.cfg.output_sample_rate)
            session.data.update(segment_samples=self._segmenter.seg_out,
                                raw_segment_samples=self._segmenter.hw_need,
                                warmup_packets=self.cfg.warmup_frames,
                                resample_up=self._segmenter.resample_p,
                                resample_down=self._segmenter.resample_q)
            opened = _open_rx_stream(self.cfg)
            clock = session.readback(opened)
            worker.start()
            transport.receive_live(uhd, opened, clock, self._ring, self._stop,
                                   self.cfg.warmup_frames, guard_samples=self.cfg.guard_samples)
        except Exception as exc:
            self._failed(exc)
        finally:
            del opened
            self._ring.close()
            if worker.ident is not None:
                worker.join()
            if session:
                try:
                    session.write('failed' if self.error else 'complete', stats=self.stats(),
                                  error=str(self.error) if self.error else None)
                except Exception as exc:
                    self._failed(exc)
        if self.error:
            if self.on_error:
                self.on_error(self.error)
            else:
                raise self.error

    def start(self):
        if self._thread is not None:
            if self._thread.is_alive():
                raise RuntimeError("采集线程仍在运行")
            self._ring = transport.FrameRing(self._segmenter.hw_need)
            self.metadata_path = self._metadata_path or transport.session_path('live')
            self.error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="N310-RX", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and threading.current_thread() not in (self._thread, self._worker):
            self._thread.join()
        return self.stats()


def _open_rx_stream(cfg: N310Config):
    opened = transport.open_stream(uhd, cfg, cfg.hw_sample_rate)
    return (*opened, float(opened[0].get_rx_rate(opened[2])))
