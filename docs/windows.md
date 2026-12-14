# Windows 上使用 N310 检测站

## 准备环境

本项目的 Windows 入口沿用 `n310-uhd315` 环境。对使用 UHD 3.15 的 N310，准备与设备相配的主机 UHD、DLL 和 PyUHD 绑定。已有环境可直接激活。新环境可按以下示例安装 Python 侧依赖，再配置匹配该 Python 版本的 UHD 绑定。

```bat
conda create -n n310-uhd315 python=3.10 numpy scipy matplotlib tk
conda activate n310-uhd315
python -c "import sys, tkinter, numpy, scipy, matplotlib; print(sys.executable)"
python -c "import uhd; print(uhd.__file__); print(uhd.types.TimeSpec(1.0).to_ticks(61440000))"
```

最后一条命令只检查导入和时间戳换算，预期输出包含 `61440000`。仅预览已有 DAT 或运行下面的离线测试时可以跳过 UHD。采集、预览和接收测试均无需加载模型。

## 启动与操作

在项目根目录双击 [启动检测站_UHD315.bat](../启动检测站_UHD315.bat)，或在已激活环境的终端运行以下命令。

```bat
python usrp_detector\drone_rf_station_app.py
```

脚本以自身所在目录为工作目录。若双击时找不到 Conda，可将环境变量 `N310_ACTIVATE` 设为本机 `Scripts\activate.bat` 的完整路径，或在 Anaconda Prompt 中激活环境后执行上述命令。

1. **预览**。在“采集与可视化”页打开 float32 小端、I/Q 交错的 DAT。预览默认按 60 MS/s 和 50 ms 分段，滑块可切换片段。
2. **录制**。选择有写权限且空间充足的数据根目录，检查 IP、天线、硬件采样率和增益。勾选“测试采集”可免填型号与个体 ID。点击“开始采集”后程序先开流，再丢弃预热包。收满完整段后停流，逐段重采样并写盘。进度条表示接收进度，达到 100% 后仍需等待转换和写盘。
3. **实时检测**。先加载匹配的模型目录，再从实时检测页启动。原有 S3R 入口需要 TensorFlow、Keras、训练时的三个模型模块以及包含配置、权重、类别中心和边界参数的 run 目录，具体导入见 [推理引擎](../usrp_detector/s3r_inference_engine.py)。这些外部依赖和训练资产由使用者准备。模型输入默认每段 50 ms。单独运行 `python usrp_detector\usrp_realtime_app.py` 可在 UHD 和 DAT 循环回放间切换。

默认万兆配置是主机 `192.168.20.1/24`、设备 `192.168.20.2`、天线 `TX/RX`。硬件采样率由 122.88 MHz 主时钟除以抽取因子得到。默认 61.44 MS/s 经 125/128 重采样输出 60 MS/s，每段 3,072,000 个硬件样点变成 3,000,000 个复数样点，DAT 占 24,000,000 字节。2 秒约 960 MB，转换时还需为原始样本和工作数组预留内存。长录制建议分批进行。

## 连续性与会话文件

接收器用设备时间戳换算样点位置。遇到时间前跳或回退，会清空未满段，从新包重新组段。溢出、乱序、时间戳缺失或超时也会清空未满段。带错误的数据包整包丢弃，默认在溢出后再跳过 8192 个硬件样点。

- **分段录制**按最接近请求时长的完整段数保存，至少一段。段内连续，段间可能有时间缺口。按录制时的片段长度从文件开头切片。若要求整次采集连续，可调用 `N310Recorder(cfg).record(duration_sec, path, strict=True)`，断点会终止录制，保留失败记录。
- **文件**。例如 `0.dat` 的会话记录为 `0.dat.json`，含请求值、硬件回读值、每段首个样点的位置 `segment_ticks` 与统计。发生断点时另写 `0.overflow.json`。程序会拒绝覆盖已有 DAT 或会话记录。失败后重试应使用新编号。
- **实时检测**。默认会话记录写在项目的 `recordings` 下，文件名以 `live_` 或 `realtime_` 开头。也可通过 `metadata_path` 指定。正常停止会等已入队的帧处理完。DAT 回放每次循环丢弃不足一段的文件尾部，避免拼入下一轮。请把录制标记与 DAT 一起保留。若标记显示存在断点，录制段长必须为模型段长的整数倍。没有标记的旧 DAT 无法自动识别文件内部的缺口。

| 字段 | 如何判断 |
| --- | --- |
| `status`、`rx_contiguous` | `complete` 表示会话正常收尾。另查 `rx_contiguous` 判断接收时间是否连续，再查丢帧数判断处理是否跟上。 |
| `hardware_overflows`、`timestamp_gaps` | 分别统计设备报告溢出、有效时间戳与下一预期位置不一致的次数。 |
| `missing_timestamps`、`sequence_errors`、`rx_errors` | 分别统计无时间戳、乱序标志及其他接收错误。溢出和乱序可能同时出现。 |
| `discarded_partial_samples`、`discarded_packet_samples`、`guard_samples` | 分别统计未满段、无效包和溢出保护丢弃的样点。无法据此推算设备未送达的样点数。 |
| `dropped_frames`、`dropped_frame_indices` | 两帧等待队列已满时丢弃新到的完整帧，记录数量和从零开始的序号。正在推理的帧另占一个槽。 |
| `queued_at_stop`、`in_flight_at_stop` | 停收时等待和处理中的帧数。正常排空后 `queued_frames` 和 `in_flight` 都应为零。 |

停机排空后，实时流的 `input_frames` 应等于 `completed_frames + failed_frames + dropped_frames + cancelled_frames`。其中取消数表示回调失败后未执行的排队帧。

## 故障排查

| 现象 | 建议 |
| --- | --- |
| 找不到 PyUHD 或 DLL | 在启动终端核对上面的解释器与绑定路径，确认 UHD 的 DLL 目录可被当前环境找到。 |
| 找不到 N310 或实际速率不符 | 检查网口、子网、设备地址与主时钟。默认设备参数含 `type=n3xx` 和 `master_clock_rate=122880000`。自定义 `device_args` 会替换整串参数。回读采样率不匹配时程序会在开流前报错。 |
| 经常溢出或时间戳跳变 | 检查链路和 MTU。默认接收帧长 1472 字节。先降低硬件采样率复测，千兆可先试 15.36 或 7.68 MS/s。30.72 MS/s 的 sc16 净载荷已约 0.98 Gbit/s，还需协议开销。 |
| 时间连续但队满丢帧 | 比较处理耗时与片段时长。用 DAT 回放检查预处理和模型的耗时，区分推理积压与链路故障。 |
| 只有失败记录，没有 DAT | 查看同名 `.dat.json` 的 `error` 和 `stats`。检查时间戳、采样率、权限、磁盘和内存，再用新文件名重试。 |

## 离线回归

从仓库根目录运行，无需设备、模型权重或 GUI 窗口。

```bat
python -B -m unittest discover -s tests -p "test_n310_capture.py" -v
python -B -m unittest discover -s tests -p "test_station_stream.py" -v
```

测试用模拟收流和合成 IQ 验证重采样、DAT、STFT、模型输入、缓冲区复用、时间断点、溢出保护、慢回调、失败退出及循环回放。安装 PyUHD 时还会使用其时间戳和流命令类型，设备构造器始终被替换。Windows 双击启动、物理网卡吞吐、设备时钟与真实模型准确性仍需在目标环境验证。
