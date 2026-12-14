# USRP N310 无人机 RF 检测站

使用 USRP-LW N310 采集 2.4 GHz 射频信号，按 50 ms 片段预览频谱、保存 I/Q，或加载外部模型检测。默认硬件采样率为 61.44 MS/s，录制前按 125/128 重采样到 60 MS/s，与 [MATLAB 采集脚本](Receiver_N310_base.m) 对齐。

| 任务 | 入口 |
| --- | --- |
| Windows 安装、启动与排障 | [Windows 指南](docs/windows.md) · [启动检测站_UHD315.bat](启动检测站_UHD315.bat) |
| Apple Silicon M5 配置与无设备自检 | [macOS 指南](docs/macos.md) · [environment-m5.yml](environment-m5.yml) · [启动检测站_M5.command](启动检测站_M5.command) |
| 通过 GUI 录制、预览或实时检测 | [检测站](usrp_detector/drone_rf_station_app.py) · [UHD 与 DAT 循环回放](usrp_detector/usrp_realtime_app.py) |
| 逐段检查已录 DAT、检查预处理后的 NPY | [DAT 命令行](usrp_detector/detect_matlab_dat.py) · [NPY 界面](usrp_detector/s3r_detector_app.py) |
| CFR-DMN 采集、MLX 定时回放与参考对照 | [操作步骤](docs/macos.md#cfr-dmn) · [源码](cfr_dmn_m5/) |

## 启动检测站

Windows 沿用 UHD 3.15 的批处理入口，也可以在仓库根目录运行以下命令。

```bat
conda activate n310-uhd315
python usrp_detector\drone_rf_station_app.py
```

macOS M5 按平台指南建好环境后，可先自检，再打开主站。

```zsh
./启动检测站_M5.command check
./启动检测站_M5.command
```

**采集与可视化**支持直接打开历史 DAT，预览无需模型。**实时检测**使用与输入匹配的 S3R 开放集模型或 ONNX 闭集分类器。CFR-DMN 另有独立的采集和采后回放命令，定时回放的延迟不代表设备在线推理性能。

## 设备与数据约定

- 按当前台站默认配置，N310 的 SFP+1 为 `192.168.20.2`，主机为 `192.168.20.1/24`，接收天线为 `TX/RX`。设备 MPM 与主机 PyUHD 均使用 UHD 3.15。
- 硬件速率可选 61.44、30.72、15.36 和 7.68 MS/s。61.44 MS/s 需要万兆链路，USB 万兆网卡也可能发生溢出。降采样率会缩小实际接收带宽。
- DAT 为小端 float32 I/Q 交错数据。60 MS/s 的 50 ms 片段含 3,000,000 个复数样点，占 24,000,000 字节。发生溢出后，分段录制丢弃尚未完成的片段，段间可能有时间缺口。请保留配套的 `.dat.json` 和 `.overflow.json`（如有）。
- 默认录制目录为 Windows 的 `E:\USRP\recordings` 或 macOS 的 `~/USRP/recordings`，可在主站修改。批量处理可运行 `python process_recordings.py --recordings <录制目录>`，另见 [STFT 脚本](STFT_hamming.py)。
- 模型、图库、参考片段、现场录制和本机报告由使用者保存在仓库外。安装配置、自检和合成数据测试均无需训练权重。
