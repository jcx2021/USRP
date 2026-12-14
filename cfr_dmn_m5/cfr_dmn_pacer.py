"""Deadline clocks for the batch-one benchmark and chunk-paced DAT replay."""

import ctypes as ct
import errno
import os
from pathlib import Path
from platform import machine, system
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep


PACING_CHOICES = ("auto", "kqueue", "mach", "native", "sleep")
LEAD_NS = 150_000


class _Timebase(ct.Structure):
    _fields_ = [("numer", ct.c_uint32), ("denom", ct.c_uint32)]


class _NativeSample(ct.Structure):
    _fields_ = [("entered_tick", ct.c_uint64), ("sleep_until_tick", ct.c_uint64),
                ("woke_tick", ct.c_uint64), ("finished_tick", ct.c_uint64),
                ("wait_status", ct.c_int32), ("did_wait", ct.c_uint32)]


class _KqueueClock:
    def __init__(self):
        self._temp = TemporaryDirectory(prefix="cfr-dmn-pacer-")
        self._fd = None
        try:
            dylib = Path(self._temp.name) / "cfr_dmn_pacer.dylib"
            source = Path(__file__).resolve().parent / "native/pacer_probe.c"
            command = ["xcrun", "--sdk", "macosx", "clang", "-arch", "arm64", "-O2", "-std=c11",
                       "-Wall", "-Wextra", "-dynamiclib", str(source), "-o", str(dylib)]
            compiled = subprocess.run(command, capture_output=True, text=True, timeout=20)
            if compiled.returncode:
                raise RuntimeError(f"pacer compiler exited {compiled.returncode}: {compiled.stderr.strip()}")
            self._lib = lib = ct.CDLL(str(dylib), use_errno=True)
            lib.cfr_pacer_open_kqueue.argtypes = []
            lib.cfr_pacer_open_kqueue.restype = ct.c_int32
            lib.cfr_pacer_now.argtypes = []
            lib.cfr_pacer_now.restype = ct.c_uint64
            u32p = ct.POINTER(ct.c_uint32)
            lib.cfr_pacer_timebase.argtypes = [u32p, u32p]
            lib.cfr_pacer_timebase.restype = ct.c_int32
            lib.cfr_pacer_wait_kqueue.argtypes = [ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_uint32, ct.POINTER(_NativeSample)]
            lib.cfr_pacer_wait_kqueue.restype = ct.c_int32

            numer, denom = ct.c_uint32(), ct.c_uint32()
            if lib.cfr_pacer_timebase(ct.byref(numer), ct.byref(denom)) or not numer.value or not denom.value:
                raise RuntimeError("failed to read Mach timebase for kqueue")
            self._numer, self._denom = numer.value, denom.value
            self._lead_ticks = LEAD_NS * self._denom // self._numer
            self._offset = self._clock_offset()
            self._sample = _NativeSample()
            self._open_queue()
            self.wait(perf_counter_ns() + 1_000_000)
        except BaseException:
            self.close()
            raise

    def _clock_offset(self):
        # Use the tightest paired read to align Mach ticks with Python input deadlines.
        samples = []
        for _ in range(16):
            before = perf_counter_ns()
            ticks = self._lib.cfr_pacer_now()
            after = perf_counter_ns()
            samples.append((after - before, (before + after) // 2 - ticks * self._numer // self._denom))
        return min(samples)[1]

    def _open_queue(self):
        fd = self._lib.cfr_pacer_open_kqueue()
        if fd < 0:
            raise OSError(ct.get_errno(), "kqueue creation failed")
        self._fd = fd
        os.set_inheritable(fd, False)

    def _close_queue(self):
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def wait(self, target_ns, stop=None):
        if self._fd is None:
            raise RuntimeError("kqueue pacer is closed")
        target = ((target_ns - self._offset) * self._denom + self._numer - 1) // self._numer
        while (stop is None or not stop.is_set()) and perf_counter_ns() < target_ns:
            status = self._lib.cfr_pacer_wait_kqueue(self._fd, target, self._lead_ticks, 1, ct.byref(self._sample))
            if status == errno.EINTR:
                # A signal can leave the old registration armed. Keep the original deadline.
                self._close_queue()
                self._open_queue()
            elif status:
                raise OSError(status, "critical kqueue wait failed")

    def close(self):
        try:
            self._close_queue()
        finally:
            self._temp.cleanup()


class DeadlinePacer:
    """Use critical kqueue on Apple Silicon with explicit historic clock controls."""

    def __init__(self, mode="auto"):
        if mode not in PACING_CHOICES:
            raise ValueError(f"unknown pacer: {mode}")
        self._kqueue = self._mach = None
        self.fallback_reason = None
        self.name = "sleep"
        darwin = system() == "Darwin"
        apple_silicon = darwin and machine() == "arm64"
        if mode == "kqueue" and not apple_silicon:
            raise RuntimeError("kqueue pacer needs native arm64 macOS")
        if mode == "mach" and not darwin:
            raise RuntimeError("Mach pacer needs macOS")
        if mode in ("auto", "kqueue") and apple_silicon:
            try:
                self._kqueue = _KqueueClock()
                self.name = "kqueue_note_critical"
                return
            except (OSError, AttributeError, RuntimeError, subprocess.SubprocessError) as error:
                if mode == "kqueue":
                    raise
                self.fallback_reason = f"critical kqueue unavailable at startup: {error}"
        if mode != "sleep" and darwin:
            self._init_mach()

    def _init_mach(self):
        lib = ct.CDLL(None)
        lib.mach_timebase_info.argtypes = [ct.POINTER(_Timebase)]
        lib.mach_timebase_info.restype = ct.c_int
        lib.mach_absolute_time.argtypes = []
        lib.mach_absolute_time.restype = ct.c_uint64
        lib.mach_wait_until.argtypes = [ct.c_uint64]
        lib.mach_wait_until.restype = ct.c_int
        base = _Timebase()
        if lib.mach_timebase_info(ct.byref(base)) or not base.numer or not base.denom:
            raise RuntimeError("mach_timebase_info failed")
        self._numer, self._denom = base.numer, base.denom
        self._mach, self.name = lib, "mach_wait_until"

    def wait(self, target_ns, stop=None):
        if self._kqueue is not None:
            self._kqueue.wait(target_ns, stop)
            return
        while stop is None or not stop.is_set():
            remaining = target_ns - perf_counter_ns()
            if remaining <= 0:
                return
            if remaining <= 200_000:
                continue
            if self._mach is None:
                sleep((remaining - LEAD_NS) / 1e9)
            else:
                now_ticks = self._mach.mach_absolute_time()
                coarse_ns = target_ns - perf_counter_ns() - LEAD_NS
                if coarse_ns <= 0:
                    continue
                ticks = coarse_ns * self._denom // self._numer
                status = self._mach.mach_wait_until(now_ticks + ticks)
                if status:
                    raise RuntimeError(f"mach_wait_until failed with kernel status {status}")

    def close(self):
        if self._kqueue is not None:
            self._kqueue.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
