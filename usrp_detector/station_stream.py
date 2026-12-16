"""Station IQ transport for N310 recording and live inference.

One producer, one consumer. A discontinuity cancels only the partial slot.
A frame in use cannot be overwritten while the next frame is assembled.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from threading import Condition

import numpy as np


class FrameRing:
    """Nonblocking admission at frame completion, with a bounded ready queue."""

    def __init__(self, segment_samples: int, queue_size: int = 2):
        if queue_size < 1:
            raise ValueError("queue size must be positive")
        self._limit = queue_size
        self._free = deque(range(queue_size + 2))
        self._ready = deque()
        self._cv = Condition()
        self._slot = self._free.popleft()
        self._filled = self._discarded = 0
        self._input = self._completed = self._failed = self._active = 0
        self._drops = []
        self._cancelled = 0
        self._queued_at_stop = self._active_at_stop = None
        self._closed = False
        self.rx = RxContinuity()
        self.allocate_slots(segment_samples)

    def allocate_slots(self, segment_samples):
        """A hardware source may set its raw frame length before the first push."""
        if segment_samples < 1:
            raise ValueError("segment length must be positive")
        with self._cv:
            if self._input or self._filled or self._closed:
                raise RuntimeError("cannot change the frame size of an active stream")
            self.segment_samples = segment_samples
            # One writer and one consumer in addition to the ready queue.
            self._storage = []
            for _ in range(self._limit + 2):
                slot = np.empty(segment_samples, dtype=np.complex64)
                slot.fill(0)
                self._storage.append(slot)

    def _offer(self, frame, slot):
        index = self._input
        self._input += 1
        if len(self._ready) == self._limit:
            self._drops.append(index)
            return False
        self._ready.append((index, slot, frame))
        self._cv.notify()
        return True

    def offer_owned(self, frame):
        """Enqueue an already complete, independently owned frame."""
        with self._cv:
            if self._closed or self._filled:
                raise RuntimeError("cannot inject into a closed or partial stream")
            return self._offer(frame, None)

    def push(self, chunk):
        data = np.asarray(chunk, dtype=np.complex64).reshape(-1)
        offset = 0
        while offset < data.size:
            with self._cv:
                if self._closed:
                    raise RuntimeError("ring already closed")
                count = min(data.size - offset, self.segment_samples - self._filled)
                dest = self._storage[self._slot]
                dest[self._filled:self._filled + count] = data[offset:offset + count]
                offset += count
                self._filled += count
                if self._filled == self.segment_samples:
                    frame = dest.view()
                    frame.flags.writeable = False
                    if self._offer(frame, self._slot):
                        self._slot = self._free.popleft()
                    self._filled = 0

    @property
    def pending_samples(self):
        with self._cv:
            return self._filled

    def reset_partial(self):
        with self._cv:
            discarded = self._filled
            self._discarded += discarded
            self._filled = 0
            return discarded

    def close(self, *, cancel_pending=False):
        """Snapshot backlog before draining or releasing the consumer."""
        with self._cv:
            if not self._closed:
                self.reset_partial()
                self._queued_at_stop = len(self._ready)
                self._active_at_stop = self._active
                self._closed = True
                self._cv.notify_all()
            if cancel_pending:
                self._cancelled += len(self._ready)
                self._ready.clear()

    @contextmanager
    def acquire(self, *, wait=True, transfer=False):
        with self._cv:
            if wait:
                self._cv.wait_for(lambda: self._ready or self._closed)
            if self._active:
                raise RuntimeError("only one consumer is supported")
            item = self._ready.popleft() if self._ready else None
            if item is not None:
                self._active = 1
        if item is None:
            yield None
            return
        index, slot, frame = item
        ok = False
        try:
            if transfer and slot is not None:
                # Legacy callbacks may keep their array. Give away this slot's
                # backing store instead of making a second full-frame copy.
                # The two live paths only borrow slots and never allocate here.
                frame = self._storage[slot]
                self._storage[slot] = np.empty_like(frame)
            yield index, frame
            ok = True
        finally:
            with self._cv:
                self._active = 0
                if slot is not None:
                    self._free.appendleft(slot)
                if ok:
                    self._completed += 1
                else:
                    self._failed += 1

    def consume(self, handler, on_error, *, fail_fast=False):
        while True:
            try:
                with self.acquire() as item:
                    if item is None:
                        return
                    handler(*item)
            except Exception as error:
                on_error(error)
                if fail_fast:
                    self.close(cancel_pending=True)
                    return

    def pending(self):
        with self._cv:
            return tuple(item[2] for item in self._ready)

    def stats(self):
        with self._cv:
            return dict(input_frames=self._input, completed_frames=self._completed,
                        failed_frames=self._failed, cancelled_frames=self._cancelled,
                        dropped_frames=len(self._drops),
                        dropped_frame_indices=list(self._drops), queued_frames=len(self._ready),
                        in_flight=self._active, queued_at_stop=self._queued_at_stop,
                        in_flight_at_stop=self._active_at_stop,
                        discarded_partial_samples=self._discarded, **self.rx.stats())


class IQRingBuffer:
    """Synchronous adapter. A retained callback array owns its memory."""

    def __init__(self, segment_samples, on_segment, *, max_segments=4):
        self.segment_samples = segment_samples
        self.on_segment = on_segment
        self._ring = FrameRing(segment_samples, max_segments)

    def reset_partial(self):
        return self._ring.reset_partial()

    def push(self, chunk):
        data = np.asarray(chunk, dtype=np.complex64).reshape(-1)
        for start in range(0, data.size, self.segment_samples):
            self._ring.push(data[start:start + self.segment_samples])
            with self._ring.acquire(wait=False, transfer=True) as item:
                if item is not None:
                    self.on_segment(item[1])


class RxClock:
    """Measured N310 rates. Each sample spans an integer number of master ticks."""

    def __init__(self, sample_rate, master_rate):
        self.sample_rate = float(sample_rate)
        self.master_rate = float(master_rate)
        if not math.isfinite(self.sample_rate) or self.sample_rate <= 0:
            raise RuntimeError(f"invalid hardware sample rate {self.sample_rate}")
        ratio = self.master_rate / self.sample_rate
        if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio, round(ratio), rel_tol=1e-12):
            raise RuntimeError(f"invalid master clock {self.master_rate} Hz for RX rate {self.sample_rate} Hz")
        self.ticks_per_sample = round(ratio)


class RxContinuity:
    """Check exact master ticks while keeping public timestamps in RX samples."""

    def __init__(self):
        self.hardware_overflows = self.timestamp_gaps = self.missing_timestamps = 0
        self.sequence_errors = self.rx_errors = self.recv_calls = 0
        self.first_tick = self.expected_tick = None
        self._expected_master_tick = None
        self.discarded_packet_samples = self.guard_samples = 0

    def stats(self):
        return {name: value for name, value in vars(self).items() if not name.startswith("_")}

    @staticmethod
    def has_discontinuity(stats):
        return any(stats[key] for key in ("hardware_overflows", "timestamp_gaps",
                                          "missing_timestamps", "sequence_errors", "rx_errors"))

    def check(self, types, md, count, clock: RxClock, reset=None, *, strict=False):
        self.recv_calls += 1
        code = md.error_code
        problem = None
        master_tick = None
        out_of_sequence = getattr(md, "out_of_sequence", False)
        if out_of_sequence:
            self.sequence_errors += 1
        if code == types.RXMetadataErrorCode.overflow:
            self.hardware_overflows += 1
            problem = "RX overflow"
        elif code != types.RXMetadataErrorCode.none or count <= 0:
            self.rx_errors += 1
            reason = md.strerror() if hasattr(md, "strerror") else code
            problem = f"RX error {reason}, samples={count}"
        elif out_of_sequence:
            problem = "out-of-sequence packet"
        elif not getattr(md, "has_time_spec", False) or getattr(md, "time_spec", None) is None:
            self.missing_timestamps += 1
            problem = "missing RX timestamp"
        else:
            master_tick = int(md.time_spec.to_ticks(clock.master_rate))
            if self._expected_master_tick is not None and master_tick != self._expected_master_tick:
                self.timestamp_gaps += 1
                problem = f"expected master tick {self._expected_master_tick}, got {master_tick}"
        if problem:
            if reset is not None:
                reset()
            self.expected_tick = self._expected_master_tick = None
            if master_tick is None:
                self.discarded_packet_samples += max(0, count)
            if strict or code not in (types.RXMetadataErrorCode.none,
                                      types.RXMetadataErrorCode.overflow,
                                      getattr(types.RXMetadataErrorCode, "timeout", None)):
                raise RuntimeError(problem)
            if master_tick is None:
                return False
            # First valid packet after a gap starts an entirely new segment.
        if self.expected_tick is None:
            # A timestamp can lie on a half-sample boundary. Round only the
            # anchor of a contiguous run, then advance by integer sample counts.
            self.expected_tick = int(md.time_spec.to_ticks(clock.sample_rate))
            if self.first_tick is None:
                self.first_tick = self.expected_tick
        self.expected_tick += count
        self._expected_master_tick = master_tick + count * clock.ticks_per_sample
        return True


def open_stream(uhd, cfg, rate):
    """Open a single fc32 channel and allocate one reusable recv buffer."""
    ch = int(cfg.rx_channel)
    dev = uhd.usrp.MultiUSRP(cfg.resolve_device_args())
    if cfg.rx_subdev_spec.strip():
        dev.set_rx_subdev_spec(uhd.usrp.SubdevSpec(cfg.rx_subdev_spec))
    dev.set_master_clock_rate(cfg.master_clock_rate)
    dev.set_rx_rate(rate, ch)
    dev.set_rx_freq(uhd.libpyuhd.types.tune_request(cfg.centre_freq), ch)
    dev.set_rx_gain(cfg.gain, ch)
    if cfg.antenna:
        dev.set_rx_antenna(cfg.antenna, ch)
    args = uhd.usrp.StreamArgs("fc32", "sc16")
    args.channels = [ch]
    stream = dev.get_rx_stream(args)
    block = np.empty(stream.get_max_num_samps(), dtype=np.complex64)
    return dev, stream, ch, block, uhd.types.RXMetadata()


@contextmanager
def receiving(uhd, stream):
    command = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    command.stream_now = True
    stream.issue_stream_cmd(command)
    try:
        yield
    finally:
        stream.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))


def rx_chunks(uhd, opened, clock, rx, reset, *, warmup=0, guard_samples=0,
              stop=None, strict=False):
    """Yield views valid until the next recv. The caller owns the receiving context."""
    _, stream, _, block, md = opened[:5]
    guard_left = 0
    while stop is None or not stop.is_set():
        count = int(stream.recv(block, md, 0.5))
        if (count == 0 and stop is not None and stop.is_set()
                and md.error_code == uhd.types.RXMetadataErrorCode.timeout):
            return
        if not rx.check(uhd.types, md, count, clock, reset, strict=strict):
            if md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                guard_left = guard_samples
            continue
        if warmup > 0:
            warmup -= 1
            continue
        skip = min(count, guard_left)
        rx.guard_samples += skip
        guard_left -= skip
        if skip < count:
            yield block[skip:count]


def receive_live(uhd, opened, clock, ring, stop, warmup=0, *, guard_samples=0):
    with receiving(uhd, opened[1]):
        for chunk in rx_chunks(uhd, opened, clock, ring.rx, ring.reset_partial,
                               warmup=warmup, guard_samples=guard_samples, stop=stop):
            ring.push(chunk)


def session_path(prefix, folder=None):
    folder = Path(folder) if folder else Path(__file__).resolve().parents[1] / "recordings"
    return folder / f"{prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%fZ}.json"


class Session:
    """Persist requested and measured hardware values, even on an aborted run."""

    def __init__(self, path, mode, cfg, rx_rate, output_rate):
        self.path = Path(path)
        self.data = dict(mode=mode, started_utc=datetime.now(timezone.utc).isoformat(),
                         rx_channel=cfg.rx_channel, rx_subdev_spec=cfg.rx_subdev_spec,
                         requested=dict(rx_rate_hz=rx_rate, center_hz=cfg.centre_freq,
                                        master_clock_hz=cfg.master_clock_rate,
                                        gain_db=cfg.gain, antenna=cfg.antenna),
                         sample_rate_hz=output_rate)
        self.write("opening")

    def readback(self, opened):
        dev, _, ch, _, _ = opened[:5]
        actual = self.data["actual"] = {}
        rate = float(opened[5] if len(opened) > 5 else dev.get_rx_rate(ch))
        if not math.isfinite(rate) or rate <= 0:
            raise RuntimeError(f"invalid hardware sample rate {rate}")
        actual["rx_rate_hz"] = rate
        if not math.isclose(rate, self.data["requested"]["rx_rate_hz"], abs_tol=0.5, rel_tol=0):
            raise RuntimeError(f"RX rate mismatch: {rate} Hz, requested {self.data['requested']['rx_rate_hz']} Hz")
        for key, value in (("center_hz", dev.get_rx_freq(ch)), ("gain_db", dev.get_rx_gain(ch)),
                           ("master_clock_hz", dev.get_master_clock_rate())):
            if not math.isfinite(value):
                raise RuntimeError(f"invalid hardware readback {key}={value}")
            actual[key] = float(value)
        actual["antenna"] = str(dev.get_rx_antenna(ch))
        clock = RxClock(rate, actual["master_clock_hz"])
        self.write("running")
        return clock

    def write(self, status, **fields):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data.update(status=status, **fields)
        if status in ("complete", "failed"):
            self.data["ended_utc"] = datetime.now(timezone.utc).isoformat()
            # A live session can finish normally after dropping discontinuous input.
            stats = self.data["stats"]
            self.data["rx_contiguous"] = (
                stats["first_tick"] is not None and not RxContinuity.has_discontinuity(stats)
            )
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
        tmp.replace(self.path)


def stats_line(stats):
    return (f"输入 {stats['input_frames']}，完成 {stats['completed_frames']}，"
            f"失败 {stats['failed_frames']}，满队丢弃 {stats['dropped_frames']}，"
            f"取消 {stats['cancelled_frames']}，溢出 {stats['hardware_overflows']}，"
            f"时间跳变 {stats['timestamp_gaps']}，停收时排队 {stats['queued_at_stop']}，"
            f"在途 {stats['in_flight_at_stop']}")
