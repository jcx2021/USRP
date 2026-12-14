"""Compare single-pass STFT resizing with the previous two-pass transform."""

import os
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom
from scipy.signal import stft

from usrp_detector.iq_preprocess import (
    DEFAULT_PREPROCESS,
    compute_complex_stft,
    fftshift_crop,
    iq_to_zscore_spectrogram,
    zscore_single,
)


def two_pass_stft(iq, cfg):
    hop = int(cfg.n_fft * (1 - cfg.hop_ratio))
    _, _, z = stft(
        iq, fs=cfg.sample_rate, window=np.hamming(cfg.n_fft),
        nperseg=cfg.n_fft, noverlap=cfg.n_fft - hop, return_onesided=False,
    )
    channels = []
    for part in (z.real, z.imag):
        if cfg.freq_size and part.shape[0] > 1:
            part = zoom(part, (cfg.freq_size / part.shape[0], 1), order=1)
        if cfg.time_size and part.shape[1] > 1:
            part = zoom(part, (1, cfg.time_size / part.shape[1]), order=1)
        channels.append(part)
    return np.stack(channels)


class SpectrogramTest(unittest.TestCase):
    def test_resize_axes(self):
        rng = np.random.default_rng(42)
        iq = rng.normal(size=4096) + 1j * rng.normal(size=4096)
        for dtype in (np.complex64, np.complex128):
            for freq, time in ((0, 0), (0, 39), (71, 0), (37, 55), (79, 151), (64, 129)):
                with self.subTest(dtype=dtype, freq=freq, time=time):
                    cfg = replace(DEFAULT_PREPROCESS, n_fft=64, freq_size=freq, time_size=time)
                    signal = iq.astype(dtype)
                    actual = compute_complex_stft(signal, cfg)
                    expected = two_pass_stft(signal, cfg)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.shape, (2, freq or 64, time or 129))
                    eps = np.finfo(expected.dtype).eps
                    np.testing.assert_allclose(actual, expected, rtol=2 * eps, atol=eps)

    def test_singleton_axes_are_not_expanded(self):
        cfg = replace(DEFAULT_PREPROCESS, n_fft=1, hop_ratio=0)
        signal = np.array([1 + 2j], dtype=np.complex64)
        result = compute_complex_stft(signal, cfg)
        self.assertEqual(result.shape, (2, 1, 1))
        np.testing.assert_array_equal(result, two_pass_stft(signal, cfg))

    def check_frame(self, iq):
        cfg = DEFAULT_PREPROCESS
        self.assertEqual(len(iq), cfg.samples_per_segment)
        expected = zscore_single(fftshift_crop(two_pass_stft(iq, cfg), cfg.crop_size))
        actual = iq_to_zscore_spectrogram(iq, cfg)
        self.assertEqual(actual.shape, (2, 320, 512))
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        self.assertLessEqual(np.linalg.norm(actual - expected), 5e-7 * np.linalg.norm(expected))

    def test_random_50ms_frame(self):
        rng = np.random.default_rng(7)
        iq = rng.standard_normal(DEFAULT_PREPROCESS.samples_per_segment * 2, dtype=np.float32)
        self.check_frame(iq.view(np.complex64))

    @unittest.skipUnless(os.getenv("USRP_M5_TEST_RECORDINGS"), "optional IQ recording directory")
    def test_recorded_first_frames(self):
        root = Path(os.environ["USRP_M5_TEST_RECORDINGS"]).expanduser()
        paths = sorted(root.rglob("*.dat"))
        self.assertTrue(paths, f"No .dat files in {root}")
        for path in paths:
            with self.subTest(path=path):
                iq = np.fromfile(path, dtype="<c8", count=DEFAULT_PREPROCESS.samples_per_segment)
                self.check_frame(iq)


if __name__ == "__main__":
    unittest.main()
