"""Shared model loader for N310 live, DAT and preprocessed NPY inputs."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .iq_preprocess import DEFAULT_PREPROCESS


def load_detector(run_dir: str | Path):
    """Keep the original S3R dependency chain out of recording and ONNX sessions."""
    root = Path(run_dir).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f'请选择模型目录: {root}')
    manifest = root / 'onnx_classifier.json'
    if manifest.is_file():
        return OnnxClassifier(manifest)
    if not (root / 'evaluation_results.json').is_file():
        raise FileNotFoundError(
            '模型目录缺少 onnx_classifier.json（ONNX 分类）或 evaluation_results.json（S3R）。'
        )
    try:
        from .s3r_inference_engine import S3RDetector
    except ModuleNotFoundError as exc:
        raise ImportError(f'S3R 缺少模块 {exc.name}，请检查训练代码和 TensorFlow 环境。') from exc
    return S3RDetector(str(root))


@dataclass(frozen=True)
class Classification:
    class_id: int
    class_name: str
    confidence: float
    # A classifier has no learned open-set rejection rule.
    is_known: None = None


def prediction_line(pred) -> str:
    if pred.is_known is None:
        return f'[闭集] {pred.class_name}  p={pred.confidence:.4f}'
    tag = '已知' if pred.is_known else '未知'
    return f'[{tag}] {pred.class_name}  margin={pred.min_margin:.4f}'


class OnnxClassifier:
    """Closed-set model trained with the existing 60 MS/s, 50 ms IQ preprocessing."""

    _chw = (2, DEFAULT_PREPROCESS.crop_size, DEFAULT_PREPROCESS.time_size)
    _hwc = (_chw[1], _chw[2], _chw[0])

    def __init__(self, manifest: Path):
        import onnxruntime as ort

        cfg = json.loads(manifest.read_text(encoding='utf-8-sig'))
        if not isinstance(cfg, dict) or cfg.get('preprocess') != 'iq_to_zscore_spectrogram':
            raise ValueError('清单须明确使用 iq_to_zscore_spectrogram 预处理')
        labels = cfg.get('classes')
        if (not isinstance(labels, list) or len(labels) < 2
                or not all(isinstance(s, str) and s.strip() for s in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError('classes 须按输出顺序列出至少两个不重复的类别名')
        self.known_classes = labels
        self.output = cfg.get('output')
        if self.output not in ('logits', 'probabilities'):
            raise ValueError('output 须明确指定 logits 或 probabilities，不能直接使用特征向量')
        model = cfg.get('model')
        if not isinstance(model, str) or Path(model).name != model or not model.lower().endswith('.onnx'):
            raise ValueError('model 须指定清单同目录的 .onnx 文件名')
        path = manifest.parent / model
        if not path.is_file():
            raise FileNotFoundError(f'未找到 ONNX 模型: {path}')

        cpu = ['CPUExecutionProvider']
        if 'CoreMLExecutionProvider' in ort.get_available_providers():
            try:
                self.session = ort.InferenceSession(str(path), providers=['CoreMLExecutionProvider', *cpu])
            except Exception as exc:
                # ORT can assign unsupported nodes to CPU, but a Core ML compilation
                # failure during initialization may abort construction altogether.
                self.session = ort.InferenceSession(str(path), providers=cpu)
                warnings.warn(f'Core ML 初始化失败，已改用 CPU。{exc}', RuntimeWarning, stacklevel=2)
        else:
            self.session = ort.InferenceSession(str(path), providers=cpu)
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError('只支持单输入、单分类输出的 ONNX 模型')
        x, y = inputs[0], outputs[0]
        if x.type != 'tensor(float)' or y.type != 'tensor(float)':
            raise ValueError('ONNX 输入和分类输出均须为 float32')
        if not x.shape or tuple(x.shape[1:]) not in (self._chw, self._hwc):
            raise ValueError(f'输入 {x.shape} 不符合 [N,2,320,512] 或 [N,320,512,2]')
        if not y.shape or y.shape[1:] != [len(labels)]:
            raise ValueError(f'分类输出 {y.shape} 应为 [N,{len(labels)}]')
        if any(isinstance(s[0], int) and s[0] != 1 for s in (x.shape, y.shape)):
            raise ValueError('实时推理需要批次大小为 1 或动态批次')
        self.input_name = x.name
        self.channels_first = tuple(x.shape[1:]) == self._chw

    def predict(self, spec: np.ndarray) -> Classification:
        x = np.asarray(spec)
        if x.shape not in (self._chw, self._hwc) or x.dtype.kind != 'f':
            raise ValueError(f'需要单个浮点型 Z-score 谱图，收到 {x.shape} {x.dtype}')
        if self.channels_first and x.shape == self._hwc:
            x = x.transpose(2, 0, 1)
        elif not self.channels_first and x.shape == self._chw:
            x = x.transpose(1, 2, 0)
        x = np.ascontiguousarray(x[None], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('输入包含非有限值')
        y, = self.session.run(None, {self.input_name: x})
        if y.shape != (1, len(self.known_classes)) or not np.isfinite(y).all():
            raise ValueError('分类输出形状或数值无效')
        p = y[0].astype(np.float64)
        if self.output == 'logits':
            p = np.exp(p - p.max())
            p /= p.sum()
        elif np.any((p < 0) | (p > 1)) or not np.isclose(p.sum(), 1, atol=1e-4):
            raise ValueError('模型输出不符合清单声明的概率分布')
        top = int(p.argmax())
        return Classification(top, self.known_classes[top], float(p[top]))

    def predict_batch(self, x: np.ndarray) -> list[Classification]:
        # A fixed batch of 1 is common for exported real-time models.
        if x.ndim == 3:
            return [self.predict(x)]
        if x.ndim != 4 or len(x) == 0:
            raise ValueError('需要非空的 NCHW 或 NHWC 谱图批次')
        return [self.predict(sample) for sample in x]
