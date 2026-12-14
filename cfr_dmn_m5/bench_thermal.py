"""Sample macOS thermal pressure and report performance during a continuous load."""

import ctypes as ct
import platform
import subprocess
from threading import Event, Thread
from time import perf_counter_ns

from .bench_pipeline import quantiles_ns


def command_output(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=4).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def mac_pressure_reader():
    ct.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
    objc.objc_getClass.argtypes = [ct.c_char_p]
    objc.objc_getClass.restype = ct.c_void_p
    objc.sel_registerName.argtypes = [ct.c_char_p]
    objc.sel_registerName.restype = ct.c_void_p
    address = ct.cast(objc.objc_msgSend, ct.c_void_p).value
    get_object = ct.CFUNCTYPE(ct.c_void_p, ct.c_void_p, ct.c_void_p)(address)
    get_integer = ct.CFUNCTYPE(ct.c_long, ct.c_void_p, ct.c_void_p)(address)
    instance = get_object(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    selector = objc.sel_registerName(b"thermalState")
    if not instance or not selector:
        raise RuntimeError("NSProcessInfo.thermalState is unavailable")
    states = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}

    def read():
        value = get_integer(instance, selector)
        return states.get(value, f"unknown({value})")

    return read


class ThermalSamples:
    def __init__(self, period=2.0):
        self.period = period
        self.samples = []
        self.abort = Event()
        self.error = None
        self._stop = Event()
        self._thread = None

    def __enter__(self):
        if platform.system() != "Darwin":
            self.error = "macOS thermal telemetry is unavailable on this host"
            return self
        try:
            read = mac_pressure_reader()
        except (OSError, AttributeError, RuntimeError) as error:
            self.error = str(error)
            return self

        def sample():
            while not self._stop.is_set():
                try:
                    state = read()
                except (OSError, ValueError, RuntimeError) as error:
                    self.error = str(error)
                    return
                row = {"time_ns": perf_counter_ns(), "thermal_state": state}
                # pmset may report clock/scheduler limits on some hosts. Keep the raw response.
                row["pmset_therm"] = command_output("pmset", "-g", "therm")
                self.samples.append(row)
                if state == "critical":
                    self.abort.set()
                    return
                if self._stop.wait(self.period):
                    return

        self._thread = Thread(target=sample, name="macOS thermal pressure")
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()


def sustained_windows(rows, origin_ns, end_ns, interval_s=10):
    windows = []
    width_ns = interval_s * 1_000_000_000
    for start in range(origin_ns, end_ns, width_ns):
        end = min(start + width_ns, end_ns)
        subset = [row for row in rows if start <= row["done_ns"] < end]
        windows.append({
            "start_s": (start - origin_ns) / 1e9,
            "duration_s": (end - start) / 1e9,
            "completed_frames": len(subset),
            "frames_per_s": len(subset) * 1e9 / (end - start),
            "start_to_decision_ms": quantiles_ns([row["done_ns"] - row["start_ns"] for row in subset]),
        })
    return windows
