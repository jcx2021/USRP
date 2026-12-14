"""Check the Mac's local runtimes without opening a radio or using trained weights."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter
import warnings

# ONNX opset 17: float32 [1,2,320,512] -> GlobalAveragePool -> Flatten -> [1,2].
# This graph has no weights. It tests transport and computation, not recognition.
TEST_ONNX = bytes.fromhex(
    "08083a7e0a260a01781206706f6f6c65641a06706f6f6c65642211476c6f"
    "62616c41766572616765506f6f6c0a170a06706f6f6c656412017a1a017a"
    "2207466c617474656e1207617665726167655a1d0a017812180a16080112"
    "120a0208010a0208020a0308c0020a0308800462130a017a120e0a0c0801"
    "12080a0208010a02080242021011"
)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def check_ort(ort, np, tmp):
    x = np.empty((1, 2, 320, 512), np.float32)
    x[:, 0], x[:, 1] = 0.25, 0.75
    results = {}
    for provider in ('CPUExecutionProvider', 'CoreMLExecutionProvider'):
        if provider not in ort.get_available_providers():
            raise RuntimeError(f'缺少 {provider}')
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(tmp / provider)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(TEST_ONNX, sess_options=options, providers=[provider])
        y, = session.run(None, {'x': x})
        np.testing.assert_allclose(y, [[0.25, 0.75]], atol=1e-4)
        profile = json.loads(Path(session.end_profiling()).read_text())
        used = sorted({e['args']['provider'] for e in profile if e.get('args', {}).get('provider')})
        if provider not in used:
            raise RuntimeError(f'{provider} 未实际运行，执行后端为 {used}')
        results[provider] = dict(providers_used=used, output_correct=True)
    return results


def check_recordings(folder):
    """Run a known graph on every complete 50 ms frame, always reading IQ read-only."""
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from usrp_detector.inference import load_detector
    from usrp_detector.iq_preprocess import DEFAULT_PREPROCESS, iq_to_zscore_spectrogram

    n = DEFAULT_PREPROCESS.samples_per_segment
    results, elapsed, max_error = [], [], 0.0
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / 'test.onnx').write_bytes(TEST_ONNX)
        cfg = dict(model='test.onnx', output='logits', classes=['test_I', 'test_Q'],
                   preprocess='iq_to_zscore_spectrogram')
        (tmp / 'onnx_classifier.json').write_text(json.dumps(cfg))
        detector = load_detector(tmp)
        for path in sorted(folder.rglob('*.dat')):
            if path.stat().st_size % 8 or path.stat().st_size < 8*n:
                raise ValueError(f'无完整的 float32 I/Q 片段或数据未对齐 {path}')
            iq = np.memmap(path, dtype='<c8', mode='r')
            count, tail = divmod(len(iq), n)
            for i in range(count):
                frame = iq[i*n:(i+1)*n]
                if not np.isfinite(frame).all():
                    raise ValueError(f'{path} 第 {i} 段存在无效数据')
                start = perf_counter()
                x = iq_to_zscore_spectrogram(frame)
                pred = detector.predict(x)
                elapsed.append(1000 * (perf_counter() - start))
                # Independent reference for global average pooling + softmax.
                logits = x.mean(axis=(1, 2), dtype=np.float64)
                p = np.exp(logits - logits.max())
                p /= p.sum()
                actual = np.empty(2)
                actual[pred.class_id] = pred.confidence
                actual[1 - pred.class_id] = 1 - pred.confidence
                np.testing.assert_allclose(actual, p, rtol=0, atol=1e-4)
                max_error = max(max_error, float(np.max(np.abs(actual - p))))
            results.append(dict(file=str(path.relative_to(folder)), frames=count, tail_samples=tail))
            print(f'{path.name}  {count} 段通过', file=sys.stderr, flush=True)
    if not elapsed:
        raise ValueError(f'未找到 .dat 文件 {folder}')
    return dict(files=results, frames=len(elapsed), segment_ms=50, model='Test only: channel means',
                max_probability_error=max_error, preprocess_and_test_model_ms={
                    'median': float(np.median(elapsed)), 'p95': float(np.percentile(elapsed, 95)),
                    'max': max(elapsed)})


def check():
    import uhd
    import numpy as np
    import scipy.linalg._fblas as fblas
    import tkinter as tk
    import matplotlib.backends.backend_tkagg
    import onnxruntime as ort
    import mlx.core as mx
    import tensorflow as tf
    import keras
    import coremltools

    prefix = Path(sys.prefix)
    libs = (uhd, np, ort, mx, tf, keras, coremltools, fblas, matplotlib, tk)
    for module in libs:
        if not Path(module.__file__).resolve().is_relative_to(prefix.resolve()):
            raise RuntimeError(f'{module.__name__} 位于当前环境外部，路径为 {module.__file__}')
    uhd_version = command(prefix / 'bin/uhd_config_info', '--version')
    if '3.15.0.0' not in uhd_version or platform.machine() != 'arm64':
        raise RuntimeError('需要原生 arm64 和 UHD 3.15.0.0')
    uhd.usrp.StreamArgs('fc32', 'sc16')
    uhd.types.RXMetadata()
    root = tk.Tk()
    root.withdraw()
    root.update()
    root.destroy()
    a = np.ones((256, 256), dtype=np.float32)
    with warnings.catch_warnings(record=True) as blas_warnings:
        warnings.simplefilter('always', RuntimeWarning)
        np.testing.assert_array_equal(a @ a, 256)
        rng = np.random.default_rng(5)
        b = rng.standard_normal((256, 256), dtype=np.float32)
        product = b @ b
        reference = np.einsum('ij,jk->ik', b, b, dtype=np.float64, optimize=False)
        relative_error = float(np.linalg.norm(product - reference) / np.linalg.norm(reference))
        if not np.isfinite(product).all() or not relative_error < 1e-6:
            raise ArithmeticError(f'BLAS 相对误差过大 {relative_error}')
    blas = prefix / 'lib/libcblas.3.dylib'
    accel = {
        'numpy': 'libcblas.3.dylib' in command('otool', '-L', np.core._multiarray_umath.__file__)
        and 'Accelerate.framework' in command('otool', '-L', blas),
        'scipy': 'Accelerate.framework' in command('otool', '-L', fblas.__file__),
    }
    if not all(accel.values()):
        raise RuntimeError(f'Accelerate 链接检查失败 {accel}')
    y = mx.fft.fft(mx.ones((1024,), dtype=mx.complex64), stream=mx.gpu)
    mx.eval(y)
    np.testing.assert_allclose(np.asarray(y), np.fft.fft(np.ones(1024)), atol=1e-5)
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    with tf.device('/GPU:0'):
        conv = keras.layers.Conv2D(1, 3, kernel_initializer='ones', use_bias=False)
        pred = conv(tf.ones((1, 8, 8, 1)))
        np.testing.assert_allclose(pred.numpy(), 9.0)
    if 'GPU:0' not in pred.device or 'gpu' not in str(mx.default_device()):
        raise RuntimeError(f'GPU 未启用 {pred.device}, {mx.default_device()}')
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ort_results = check_ort(ort, np, tmp)
        c = tmp / 'test.c'
        c.write_text('#include <Accelerate/Accelerate.h>\n#include <stdio.h>\n'
                     'int main(void){ FFTSetup s=vDSP_create_fftsetup(10,kFFTRadix2);'
                     'if(!s)return 1;vDSP_destroy_fftsetup(s);puts("vDSP_OK");return 0;}')
        command('clang', '-O3', c, '-framework', 'Accelerate', '-o', tmp / 'vdsp')
        vdsp = command(tmp / 'vdsp')
    packages = ('numpy', 'scipy', 'matplotlib', 'tensorflow', 'tensorflow-metal', 'keras',
                'onnxruntime', 'mlx', 'mlx-metal', 'coremltools', 'protobuf')
    hw = command('sysctl', '-n', 'machdep.cpu.brand_string', 'hw.ncpu', 'hw.memsize').splitlines()
    return dict(
        python_version=sys.version, machine=platform.machine(),
        mac_ver=platform.mac_ver()[0], mac_build=command('sw_vers', '-buildVersion'), hardware=hw,
        clang_version=command('clang', '--version').splitlines()[0], vdsp_result=vdsp,
        packages={p: version(p) for p in packages}, numpy_blas_ok=True, accelerate_linked=accel,
        numpy_blas_relative_error=relative_error,
        numpy_blas_warnings=sorted({str(w.message) for w in blas_warnings}),
        numpy_blas_backend='accelerate', ort_providers=ort.get_available_providers(),
        onnx_smoke_test=ort_results, mlx_device=str(mx.default_device()), mlx_fft_ok=True,
        mlx_fft_numeric_check_1024=True, tensorflow_conv2d_device=pred.device,
        tk_version=tk.TkVersion, n310=dict(uhd_version=uhd_version),
        pip_check=command(sys.executable, '-Im', 'pip', 'check'),
        scope='Offline runtime tests only. No N310 connection or trained model tested.',
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, help='写入 JSON 自检报告')
    parser.add_argument('--recordings', type=Path, help='对目录中每个 DAT 的完整片段运行测试模型')
    args = parser.parse_args()
    report = check()
    if args.recordings:
        report['offline_recordings_test'] = check_recordings(args.recordings)
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(result + '\n')
    print(result)
