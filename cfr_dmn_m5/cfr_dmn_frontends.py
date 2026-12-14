"""Full-frame coherent transform used by the CFR-DMN deployment."""

import ctypes
from functools import partial
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import finalize

import numpy as np


FRAME_SAMPLES = {80_000_000: 4_000_000, 60_000_000: 3_000_000}
WINDOW_SIZE = 1024
HOP = BINS = WINDOW_SIZE // 2
WINDOW = np.hamming(WINDOW_SIZE).astype(np.float32)
REFERENCE_SCALE = np.sqrt(1.0 / WINDOW.astype(np.complex64).sum() ** 2).real
SCALE = np.float32(REFERENCE_SCALE)
FIELD_SHAPE = (1, BINS, BINS, 2)
NATIVE = Path(__file__).resolve().parent / "native"


def _sample_count(length):
    count = (length + HOP - 1) // HOP
    if count < BINS:
        raise ValueError(f"need at least {BINS} adjacent STFT pairs")
    return count


def _numpy_iq(iq):
    iq = np.asarray(iq)
    if iq.ndim != 1 or iq.dtype != np.complex64:
        raise ValueError("expected one-dimensional complex64 I/Q")
    return np.require(iq, requirements=("C", "A"))


def scipy_coherent(iq, *, workers=1):
    """Portable reference with complex128 FFT and sums, and complex64 products."""
    from scipy.fft import fft

    iq = _numpy_iq(iq)
    count = _sample_count(len(iq))
    width, large = divmod(count, BINS)
    padded = np.pad(iq, (HOP, HOP + count * HOP - len(iq)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW_SIZE)[::HOP]
    z = fft(np.multiply(frames, WINDOW, dtype=np.complex128), axis=-1,
            workers=workers, overwrite_x=True)
    z *= REFERENCE_SCALE
    z = z.astype(np.complex64)
    pair = z[1:] * z[:-1].conj()
    signed = np.subtract(pair[:, ::2], pair[:, 1::2], dtype=np.complex128)
    boundary = large * (width + 1)
    first = signed[:boundary].reshape(large, width + 1, BINS).mean(axis=1)
    rest = signed[boundary:].reshape(BINS - large, width, BINS).mean(axis=1)
    spectrum = np.fft.fftshift(np.concatenate((first, rest)).T, axes=0)
    magnitude = np.abs(spectrum)
    peak = magnitude.max()
    if peak == 0:
        return np.zeros(FIELD_SHAPE, dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        spectrum /= np.sqrt(magnitude + 1e-12 * peak)
    planes = np.stack((spectrum.real, spectrum.imag)).astype(np.float32)
    np.nan_to_num(planes, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mean = planes.mean(axis=(1, 2), keepdims=True)
    std = planes.std(axis=(1, 2), keepdims=True)
    planes = (planes - mean) / np.where(std < 1e-6, np.float32(1.0), std)
    amplitude = np.abs(planes[0] + 1j * planes[1]).mean() + np.float32(1e-6)
    return np.ascontiguousarray((planes / amplitude).transpose(1, 2, 0)[None])


class _VDSPFrontend:
    def __init__(self):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("the vDSP frontend requires native arm64 macOS")
        with TemporaryDirectory(prefix="cfr-dmn-vdsp-") as tmp:
            path = Path(tmp) / "cfr_dmn_vdsp.dylib"
            subprocess.run(["/bin/sh", str(NATIVE / "build_vdsp.sh"), str(path)], check=True)
            library = ctypes.CDLL(str(path))
        data_flags = ("C_CONTIGUOUS", "ALIGNED")
        window = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=data_flags)
        iq = np.ctypeslib.ndpointer(dtype=np.complex64, ndim=1, flags=data_flags)
        field = np.ctypeslib.ndpointer(dtype=np.float32, shape=FIELD_SHAPE, flags=data_flags)
        library.cfr_vdsp_create.argtypes = (window, ctypes.c_float)
        library.cfr_vdsp_create.restype = ctypes.c_void_p
        library.cfr_vdsp_destroy.argtypes = (ctypes.c_void_p,)
        library.cfr_vdsp_destroy.restype = None
        library.cfr_vdsp_field.argtypes = (ctypes.c_void_p, iq, ctypes.c_size_t, field)
        library.cfr_vdsp_field.restype = ctypes.c_int
        self._library = library
        self._context = library.cfr_vdsp_create(WINDOW, float(SCALE))
        if not self._context:
            raise MemoryError("vDSP frontend initialization failed")
        self._finalizer = finalize(self, library.cfr_vdsp_destroy, self._context)
        self._lock = Lock()

    def __call__(self, iq):
        iq = _numpy_iq(iq)
        _sample_count(len(iq))
        output = np.empty(FIELD_SHAPE, dtype=np.float32)
        with self._lock:
            status = self._library.cfr_vdsp_field(self._context, iq, len(iq), output)
        if status != 0:
            raise RuntimeError(f"vDSP frontend failed with status {status}")
        return output


class _MLXFrontend:
    def __init__(self, stream=None):
        import mlx.core as mx

        self._mx = mx
        if stream is None:
            if platform.system() != "Darwin" or not mx.is_available(mx.gpu):
                raise RuntimeError("the MLX frontend requires a Metal GPU")
            stream = mx.gpu
        self._stream = stream
        self._window = mx.array(WINDOW)

        def plane_mean(plane):
            # Short partial reductions limit float32 error on narrowband frames.
            return plane.mean(axis=1).mean()

        def normalize_plane(plane):
            plane = mx.where(mx.isfinite(plane), plane, 0.0)
            centered = plane - plane_mean(plane)
            std = mx.sqrt(plane_mean(mx.square(centered)))
            return centered / mx.where(std < 1e-6, 1.0, std)

        def coherent(iq, window):
            count = _sample_count(iq.shape[0])
            width, large = divmod(count, BINS)
            padded = mx.pad(iq, (HOP, HOP + count * HOP - iq.shape[0]))
            frames = mx.as_strided(padded, (count + 1, WINDOW_SIZE), (HOP, 1))
            z = mx.fft.fft(frames * window, axis=-1) * float(SCALE)
            even, odd = z[:, ::2], z[:, 1::2]
            signed = even[1:] * mx.conj(even[:-1]) - odd[1:] * mx.conj(odd[:-1])
            boundary = large * (width + 1)
            rest = signed[boundary:].reshape(BINS - large, width, BINS).mean(axis=1)
            if large:
                first = signed[:boundary].reshape(large, width + 1, BINS).mean(axis=1)
                rest = mx.concatenate((first, rest), axis=0)
            half = BINS // 2
            spectrum = mx.concatenate((rest[:, half:], rest[:, :half]), axis=1).T
            magnitude = mx.abs(spectrum)
            peak = mx.max(magnitude)
            denom = mx.sqrt(magnitude + 1e-12 * peak)
            denom = mx.where(peak == 0, 1.0, denom)
            real = normalize_plane(mx.real(spectrum) / denom)
            imag = normalize_plane(mx.imag(spectrum) / denom)
            amplitude = plane_mean(mx.sqrt(mx.square(real) + mx.square(imag))) + 1e-6
            return mx.stack((real / amplitude, imag / amplitude), axis=-1)[None]

        self._coherent = mx.compile(coherent)

    def __call__(self, iq):
        mx = self._mx
        if not isinstance(iq, mx.array):
            iq = _numpy_iq(iq)
        if iq.ndim != 1 or (isinstance(iq, mx.array) and iq.dtype != mx.complex64):
            raise ValueError("expected one-dimensional complex64 I/Q")
        _sample_count(iq.shape[0])
        with mx.stream(self._stream):
            if not isinstance(iq, mx.array):
                iq = mx.array(iq)
            return self._coherent(iq, self._window)


def make_frontend(name, *, stream=None, scipy_workers=1):
    """Return an I/Q to NHWC callable. MLX returns a lazy native device array."""
    if name == "vdsp":
        return _VDSPFrontend()
    if name == "mlx":
        return _MLXFrontend(stream)
    if name == "scipy":
        return partial(scipy_coherent, workers=scipy_workers)
    raise ValueError(f"unknown coherent frontend {name!r}; choose vdsp, mlx or scipy")
