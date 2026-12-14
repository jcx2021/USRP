# 在 Apple Silicon M5 上使用 N310 检测站

[返回项目首页](../README.md) · [Windows 指南](windows.md)

从仓库根目录运行下文命令。只想确认环境是否可用时，完成前两节即可。GUI 使用 S3R 或通用 ONNX 分类器。CFR-DMN 使用独立的 I/Q 推理接口及命令行工具。

## 安装独立环境

使用原生 arm64 终端、arm64 Conda 和 Xcode Command Line Tools。`uname -m` 应输出 `arm64`。如未安装编译器，可运行 `xcode-select --install`。首次安装时选一个空目录，已配置的环境可以直接复用。

```zsh
uname -m
xcrun --find clang
export M5_PREFIX="$HOME/venvs/work3-m5"
conda env create --prefix "$M5_PREFIX" --file environment-m5.yml
conda activate "$M5_PREFIX"
python -m pip check
```

[环境文件](../environment-m5.yml) 固定 Python 3.11、UHD 3.15、NumPy 1.26、Accelerate、MLX、ONNX Runtime、TensorFlow 2.15、Keras 2 和 Metal 插件的配套版本。启动器默认使用上面的路径。若更换安装位置，在终端设好 `M5_PREFIX` 后运行启动器。首次使用真实设备前，如缺 UHD 镜像，在激活的环境内执行 `uhd_images_downloader`。

已有 Miniforge 的 `n310-uhd315` 环境可以继续使用 `./启动检测站_UHD315.command` 打开主站。该脚本默认从 `~/miniforge3` 加载 Conda，其他位置可设置 `CONDA_ROOT`。旧版 Python 3.10 可用于采集，运行 MLX 和完整自检请使用 M5 环境。

## 无设备、无模型自检

```zsh
./启动检测站_M5.command check
python -B scripts/check_m5_capture.py
python -B -m unittest discover -s tests -v
out=$(mktemp -d)
python -B -m cfr_dmn_m5.verify_ring --out "$out/ring.json"
python -B -m cfr_dmn_m5.check_frontends --output "$out/frontends.json"
```

- 环境检查需要图形桌面及可用的 Metal 设备。它检查 PyUHD 类型、Tk、Accelerate 链接和矩阵误差、MLX GPU FFT、TensorFlow Metal 卷积、ONNX CPU/CoreML 实际执行及 vDSP 编译。它不会实例化 N310。
- 模拟采集用内存接收器验证开停流、实际速率、硬件时间戳、乱序、溢出和导出。环形缓冲测试检查槽位预热、只读视图、整帧丢弃及尾部。前端测试用合成输入对照 SciPy、MLX 和 vDSP。
- 若自检报告出现 `matmul` 警告，查看 `numpy_blas_relative_error` 和各后端结果。自检会拒绝非有限结果或相对误差达到 `1e-6` 的测试矩阵。该检查只覆盖测试输入。
- 可选的历史数据测试会只读遍历所给目录下的 DAT。请只指定存放 60 MS/s 交错 I/Q 的目录。测试图仅计算两个通道的均值，不能衡量识别准确率。

```zsh
recordings="$HOME/USRP/recordings/test"
./启动检测站_M5.command check --recordings "$recordings" --report "$out/env.json"
USRP_M5_TEST_RECORDINGS="$recordings" python -B -m unittest discover -s tests -v
```

## 检测站 GUI 与通用模型

| 启动命令 | 用法 |
| --- | --- |
| `./启动检测站_M5.command` | 采集与频谱预览。也可加载模型后在实时检测页接收并推断 |
| `./启动检测站_M5.command replay` | 在 UHD 和 DAT 循环回放间切换，使用通用模型 |
| `./启动检测站_M5.command offline` | 选择已预处理的单样本或批量 NPY，进行离线检测 |

主站可双击启动。默认录制到 `~/USRP/recordings`，可选测试目录或按型号、个体和状态分目录。倒计时设为 0 即刻开始。默认接收地址为 `192.168.20.2`，主机设为 `192.168.20.1/24`。按实际接线选择接收天线。macOS 让 UHD 协商接收帧长。开始前请确认没有其他程序占用设备。

加载模型时，选择以下任一类型的外部目录。

- **S3R 开放集**需要 `evaluation_results.json`、`best.weights.h5`、训练时导出的类中心、边界和距离参数。训练模块 `work_2_CMSDTN_TCN_model`、`work_2_TFD_IBG_model` 和 `work_V2_S3R_semantics_loss_distance_compare` 及依赖需在所用环境中可导入。启动器的 `-Es` 会忽略 `PYTHONPATH` 和用户级包。原来的 `python usrp_detector/drone_rf_station_app.py` 入口也可在激活环境后使用。
- **ONNX 闭集**需要模型和同目录的 `onnx_classifier.json`。如两种清单同时存在，优先读取 ONNX。下面的示例使用两类，须按真实的输出顺序、输出类型和预处理约定填写。

```json
{
  "model": "classifier.onnx",
  "preprocess": "iq_to_zscore_spectrogram",
  "classes": ["类别一", "类别二"],
  "output": "logits"
}
```

分类器接受单路 float32 输入 `[N,2,320,512]` 或 `[N,320,512,2]`，输出为 `[N,类别数]`，批次为 1 或动态。已归一化输出将 `output` 设为 `probabilities`。界面显示类别和概率，不作未知类拒识。原始 512×512 谱图、CFR-DMN 编码器和特征向量都不符合这个接口。

需要逐段核对时，可把 `MODEL_DIR` 指向上述模型目录、`DAT` 指向已有文件，运行 `python usrp_detector/detect_matlab_dat.py "$MODEL_DIR" "$DAT"`。循环回放或在线推理可能因处理不及而丢帧。支持会话统计的台站停止后会显示统计、丢弃序号及可用的会话路径。

## CFR-DMN

### 准备私有资源

从模型提供方取得同一版本的资源，在仓库外存放。以下为示例目录，可按实际路径修改。命令行参数 `--bundle` 优先于环境变量 `CFR_DMN_BUNDLE`，Python 接口可传 `bundle_dir`。

```zsh
export CFR_DMN_BUNDLE="$HOME/USRP/models/cfr_dmn"
export DAT="$HOME/USRP/recordings/test/2.dat"
out=$(mktemp -d)
```

| 相对资源路径 | 何时需要 |
| --- | --- |
| `manifest.json`、`gallery_cfr_dmn.npz` | 所有 CFR-DMN 判决 |
| `encoder_cfr_dmn_mlx.json`、`encoder_cfr_dmn_mlx.npz` | MLX 编码器 |
| `encoder_cfr_dmn.onnx` | ONNX CPU、CoreML 及所有 60 MS/s 同段比对的 CPU 参考 |
| `reference/expected.json` 及其中列出的 `.npy` | 80 MS/s 参考判决检查 |

单路 MLX 回放只需前两行。加载器检查图库、MLX 权重和参考片段的摘要。资源缺失时请按提示补齐对应文件，避免混用不同版本。所有推理报告保留逐帧结果，可能含设备标识、类别、采集备注和本机信息。请保存在仓库外。

### 回放历史 DAT

输入为 60 MS/s、小端 float32 I/Q 交错 DAT，每帧 50 ms，含 3,000,000 个复点。文件大小须为 8 字节的整数倍。回放不拼接文件尾部与开头。对于标有接收断点的录制，录制段长应为 50 ms 的整数倍，请同时保留原有的 `.overflow.json`。若有同名 `.dat.json`，请保留它。带摘要的文件会核对 SHA-256。只有历史台站元数据或完全没有侧车时，报告会计算当前文件摘要，并用 `capture_digest_verified=false` 标明没有验证采集时的摘要。无时间戳记录的历史文件无法证明采集连续性。

```zsh
./启动检测站_M5.command cfr-replay "$DAT" --combination mlx:mlx \
  --pacer kqueue --warmup-frames 4 --out "$out/replay.json"
```

同一入口也可用 `python -B -m cfr_dmn_m5.n310_replay`。默认按 65,536 复点逐块发送，分配 4 个真实槽位，将第 0 帧在槽内预热 4 次，然后启动正式时钟，重新从第 0 帧计数。可用 `--warmup-frames 0` 做冷启动对照。每次使用新的输出文件名。

- `--pacer auto` 在原生 Apple Silicon 上优先使用绝对时间 kqueue 定时器和 `NOTE_CRITICAL`，初始化失败时回退到 Mach 并记录原因。显式 `--pacer kqueue` 失败时直接报错。定时器和 vDSP 库均在临时目录从源码编译。
- 查看 `summary.pacing_clock`、`startup`、`first_frame`、`completed_frames` 和 `buffer_dropped_frames`。延迟从一帧按计划收齐的时刻算到判决完成，超时统计包含整帧丢弃。加 `--require-realtime` 后，若 P99 达到 50 ms 或发生丢帧，程序返回非零退出码。即使通过该门槛，也可能有个别帧超时。

### 同段对照和单段推理

```zsh
python -B -m cfr_dmn_m5.bench_m5 --check-only --rates 60 --dat "$DAT" \
  --combination mlx:mlx --combination vdsp:coreml --out "$out/paired"
python -B -m cfr_dmn_m5.bench_m5 --check-only --rates 80 \
  --combination mlx:mlx --out "$out/reference"
```

第一条以同一 DAT 的摘要和起始样点配对，分别对照 SciPy 前端和 ONNX CPU 编码器，再直接比较两组结果。可用 `--dat-check-max 4` 限制比较帧数。第二条读取外部 80 MS/s、每帧 4,000,000 复点的参考集。检查 `summary.json` 中的 `passed`、`reference_check`、`n310_native_pair` 和分数差。通过表示最近候选、是否接纳和最终判决一致，分数仍可能不同。

也可用 `bash cfr_dmn_m5/run_m5.sh --check-only --rates 80 --combination mlx:mlx` 自动生成报告目录，默认位于 `~/USRP/results`。设置 `M5_RESULTS` 或 `M5_PYTHON` 可更换目录或解释器。省略 `--check-only` 会执行性能测试，包含默认 90 秒持续负载。60 MS/s 性能测试未传 DAT 时使用合成输入。

在仓库根目录运行以下示例，可对 DAT 第一帧做单次判决。

```python
import os
import numpy as np
from cfr_dmn_m5 import CFRDMNDetector

detector = CFRDMNDetector(bundle_dir=os.environ["CFR_DMN_BUNDLE"],
                          sample_rate_hz=60_000_000, frontend="mlx", backend="mlx")
iq = np.fromfile(os.environ["DAT"], dtype="<c8", count=3_000_000)
prediction = detector.predict_iq(iq)
print(prediction.decision, prediction.score)
```

拒识时 `decision` 为 -1，`individual_id` 和 `individual_name` 为空。最近候选仍保存在 `candidate_id` 和 `candidate_name` 中。

### 连接设备后单独采集

以下命令会打开 N310 接收流。请先核对实际地址、接收通道、天线、中心频率与增益，并使用新文件名。

```zsh
./启动检测站_M5.command cfr-capture --addr 192.168.20.2 --antenna TX/RX \
  --frames 4 --out "$HOME/USRP/recordings/session01.dat"
```

采集命令支持 1 到 40 帧。它要求实际速率为 61.44 MS/s，逐块校验接收状态和硬件时间戳，停流后统一重采样，成功时写 DAT 和带 SHA-256 的 `.dat.json`。失败时查看侧车的错误信息，重新采集请改用新文件名。默认使用仓库的 `usrp_detector/n310_stream.py`。如需旧采集环境，可用该环境的 Python 运行 `cfr_dmn_m5/n310_capture.py`，并用 `--station` 指定含兼容 `n310_stream.py` 的目录。

**验证范围**涵盖合成输入、模拟接收、历史 DAT 的采后定时回放和外部参考判决。CFR-DMN 的采集、重采样和回放分步运行。真实设备持续接收、网卡吞吐、现场判决准确率及从射频输入到判决的在线延迟需要另外实测。
