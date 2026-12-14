"""Hardware-free checks of the classifier, input validation and DAT replay."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort = None

from scripts.check_m5_env import TEST_ONNX
from usrp_detector.detect_matlab_dat import detect_matlab_dat
from usrp_detector.inference import load_detector, prediction_line
from usrp_detector.iq_preprocess import DEFAULT_PREPROCESS
from usrp_detector.usrp_realtime_app import rt


@unittest.skipIf(ort is None, 'optional ONNX Runtime')
class ClassifierTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'model.onnx').write_bytes(TEST_ONNX)
        self.manifest = self.root / 'onnx_classifier.json'
        # Also run on hosts without Core ML or access to its compilation cache.
        providers = patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider'])
        providers.start()
        self.addCleanup(providers.stop)

    def load(self, **options):
        cfg = dict(model='model.onnx', classes=['I', 'Q'], output='logits',
                   preprocess='iq_to_zscore_spectrogram')
        self.manifest.write_text(json.dumps({**cfg, **options}), encoding='utf-8')
        return load_detector(self.root)

    def test_classifier_layout_and_output(self):
        model = self.load()
        x = np.zeros((2, 320, 512), np.float32)
        x[1] = 1
        pred = model.predict(x)
        self.assertIsNone(pred.is_known)
        self.assertEqual(pred.class_name, 'Q')
        self.assertAlmostEqual(pred.confidence, 1 / (1 + np.exp(-1)), places=6)
        self.assertNotIn('margin', prediction_line(pred))
        batch = np.stack([x, x[::-1]]).transpose(0, 2, 3, 1)
        self.assertEqual([p.class_name for p in model.predict_batch(batch)], ['Q', 'I'])
        with self.assertRaises(ValueError):
            model.predict(x[:, :128])
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.predict(x)

    def test_reject_ambiguous_models(self):
        with self.assertRaises(FileNotFoundError):
            load_detector(self.root)
        for cfg in (dict(output='embedding'), dict(preprocess='raw_iq'),
                    dict(classes=['A', 'B', 'C']), dict(classes=['A', 'A'])):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                self.load(**cfg)
        model = self.load(output='probabilities')
        with self.assertRaises(ValueError):
            model.predict(np.ones((2, 320, 512), np.float32))
        x = np.full((2, 320, 512), 0.25, np.float32)
        x[0] = 0.75
        self.assertAlmostEqual(model.predict(x).confidence, 0.75)

    def test_coreml_initialization_failure_retries_cpu(self):
        create_session = ort.InferenceSession

        def create(path, providers):
            if 'CoreMLExecutionProvider' in providers:
                raise RuntimeError('simulated compilation failure')
            return create_session(path, providers=providers)

        with patch.object(ort, 'get_available_providers', return_value=['CoreMLExecutionProvider']), \
                patch.object(ort, 'InferenceSession', side_effect=create), \
                self.assertWarnsRegex(RuntimeWarning, 'CPU'):
            model = self.load()
        self.assertEqual(model.session.get_providers(), ['CPUExecutionProvider'])

    def test_dat_and_replay_agree(self):
        model = self.load()
        dat = self.root / 'synthetic.dat'
        np.zeros(DEFAULT_PREPROCESS.samples_per_segment, dtype='<c8').tofile(dat)
        rows = detect_matlab_dat(str(self.root), str(dat))
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]['is_known'])
        self.assertAlmostEqual(rows[0]['confidence'], 0.5)
        done = threading.Event()
        result = []

        def receive(pred, ms):
            result.append(pred)
            done.set()

        # Exercise the same zero-IQ transform on a short segment, including
        # stations with the original sample-by-sample replay queue.
        cfg = replace(DEFAULT_PREPROCESS, segment_length=4096 / DEFAULT_PREPROCESS.sample_rate)
        pipeline = rt.RealtimeS3RPipeline(model, preprocess=cfg, on_result=receive)
        source = rt.DatReplayer(str(dat), pipeline)
        pipeline.start()
        self.addCleanup(pipeline.stop)
        source.start()
        self.addCleanup(source.stop)
        self.assertTrue(done.wait(10), 'DAT replay did not produce a result')
        self.assertNotIsInstance(result[0], Exception)
        self.assertEqual(result[0].class_name, rows[0]['class_name'])
        self.assertAlmostEqual(result[0].confidence, rows[0]['confidence'])

    def test_multisegment_push_preserves_chunks(self):
        received = []
        buf = rt.IQRingBuffer(3, received.append, max_segments=5)
        data = np.arange(15, dtype=np.float32).astype(np.complex64)
        buf.push(data[:2])
        buf.push(data[2:])
        data.fill(0)
        np.testing.assert_array_equal(received, np.arange(15).reshape(5, 3))


if __name__ == '__main__':
    unittest.main()
