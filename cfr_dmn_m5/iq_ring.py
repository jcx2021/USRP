"""Bounded preallocated I/Q segment ring and MATLAB DAT reader."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition
from time import perf_counter_ns

import numpy as np


@dataclass(frozen=True)
class IQFrame:
    index: int
    ready_ns: int
    iq: np.ndarray


class IQRingBuffer:
    """Accept chunks in sample order. Acquired views stay valid until released."""

    def __init__(self, segment_samples: int, capacity: int = 4):
        if segment_samples < 1 or capacity < 1:
            raise ValueError("segment_samples and capacity must be positive")
        self.segment_samples = segment_samples
        self._storage = np.empty((capacity, segment_samples), dtype=np.complex64)
        # Fault in pages before acquisition rather than during the first recv calls.
        self._storage.fill(0)
        self._free = deque(range(capacity))
        self._ready = deque()
        self._condition = Condition()
        self._slot = None
        self._filled = 0
        self._index = 0
        self._dropped = 0
        self._tail = 0
        self._closed = False

    def _readonly_slot(self, slot_index):
        view = self._storage[slot_index].view()
        view.flags.writeable = False
        return view

    @contextmanager
    def warmup_slot(self, iq: np.ndarray, slot_index: int):
        """Use real storage before streaming, without enqueueing or advancing counters."""
        if iq.shape != (self.segment_samples,) or iq.dtype != np.complex64:
            raise ValueError("warm-up requires one full native complex64 frame")
        if not 0 <= slot_index < len(self._storage):
            raise IndexError("warm-up slot is outside the ring")
        with self._condition:
            if self._closed or self._filled or self._index:
                raise RuntimeError("warm-up requires a fresh ring before streaming")
            np.copyto(self._storage[slot_index], iq)
            yield self._readonly_slot(slot_index)

    def push(self, chunk: np.ndarray) -> None:
        if chunk.ndim != 1 or chunk.dtype != np.complex64:
            raise ValueError("chunk must be one-dimensional native complex64 I/Q")
        with self._condition:
            if self._closed:
                raise RuntimeError("cannot push into a closed ring")
            offset = 0
            while offset < chunk.size:
                if self._filled == 0:
                    self._slot = self._free.popleft() if self._free else None
                take = min(chunk.size - offset, self.segment_samples - self._filled)
                if self._slot is not None:
                    self._storage[self._slot, self._filled:self._filled + take] = chunk[offset:offset + take]
                self._filled += take
                offset += take
                if self._filled == self.segment_samples:
                    if self._slot is None:
                        self._dropped += 1
                    else:
                        self._ready.append((self._index, self._slot, perf_counter_ns()))
                        self._condition.notify()
                    self._index += 1
                    self._slot = None
                    self._filled = 0

    @contextmanager
    def acquire(self):
        """Wait for a frame or yield None when a closed ring has been drained."""
        with self._condition:
            self._condition.wait_for(lambda: self._ready or self._closed)
            item = self._ready.popleft() if self._ready else None
        if item is None:
            yield None
            return
        index, slot, ready_ns = item
        try:
            yield IQFrame(index, ready_ns, self._readonly_slot(slot))
        finally:
            with self._condition:
                self._free.append(slot)

    def close(self) -> None:
        with self._condition:
            if not self._closed:
                self._tail = self._filled
                if self._slot is not None:
                    self._free.append(self._slot)
                self._closed = True
                self._condition.notify_all()

    def stats(self) -> dict:
        with self._condition:
            return {"complete_input_frames": self._index, "buffer_dropped_frames": self._dropped,
                    "incomplete_tail_samples": self._tail, "queued_frames": len(self._ready)}


def open_dat(path) -> np.ndarray:
    """Map little-endian IEEE float32 I/Q pairs, represented as complex64 samples."""
    path = Path(path)
    size = path.stat().st_size
    if size == 0 or size % 8:
        raise ValueError(f"{path}: expected a nonempty DAT with complete 8-byte I/Q pairs")
    return np.memmap(path, mode="r", dtype="<c8")


def dat_frames(iq: np.ndarray, segment_samples: int, limit=None):
    """Yield full, non-overlapping frames at offsets in the original DAT."""
    count = len(iq) // segment_samples
    if limit is not None:
        count = min(count, limit)
    for index in range(count):
        start = index * segment_samples
        yield iq[start:start + segment_samples]
