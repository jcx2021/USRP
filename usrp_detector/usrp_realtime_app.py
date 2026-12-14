"""
USRP 实时开放集检测 GUI。

启动:
  python usrp_detector/usrp_realtime_app.py

依赖:
  - S3R 训练目录或 ONNX 分类目录
  - 实时模式需 PyUHD；无硬件可用「DAT 回放」调试
"""

from __future__ import annotations

import os
import sys
from collections import deque
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if __package__ in (None, ''):
    _pkg = os.path.dirname(os.path.abspath(__file__))
    _root = os.path.dirname(_pkg)
    for p in (_root, _pkg):
        if p not in sys.path:
            sys.path.insert(0, p)

from usrp_detector.inference import load_detector, prediction_line
from usrp_detector.ui_tasks import run_task, session_summary
from usrp_detector.ui_font import LOG_FONT, configure_tk_cjk

# The original usrp_realtime module uses a sibling import of iq_preprocess.
if __package__:
    try:
        from . import usrp_realtime as rt
    except ModuleNotFoundError as exc:
        if exc.name != 'iq_preprocess':
            raise
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from . import usrp_realtime as rt
else:
    import usrp_realtime as rt

DEFAULT_PREPROCESS, N310_DEFAULT = rt.DEFAULT_PREPROCESS, rt.N310_DEFAULT
_HAS_UHD = rt._HAS_UHD


class USRPRealtimeApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title('USRP N310 实时无人机 RF 检测')
        self.root.geometry('900x640')

        self.detector = None
        self.pipeline: rt.RealtimeS3RPipeline | None = None
        self._events = deque()
        self.source = None
        self._running = False

        self._build_ui()
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

    def _build_ui(self):
        pad = {'padx': 8, 'pady': 5}
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        # 模型
        mf = ttk.LabelFrame(main, text='1. 加载模型', padding=8)
        mf.pack(fill=tk.X, **pad)
        self.model_btn = ttk.Button(mf, text='选择 S3R / ONNX 目录', command=self.load_model)
        self.model_btn.grid(row=0, column=0)
        self.model_lbl = ttk.Label(mf, text='未加载')
        self.model_lbl.grid(row=0, column=1, padx=8, sticky=tk.W)

        # 信源
        sf = ttk.LabelFrame(main, text='2. 信号源', padding=8)
        sf.pack(fill=tk.X, **pad)
        self.src_mode = tk.StringVar(value='dat' if not _HAS_UHD else 'uhd')
        ttk.Radiobutton(sf, text='USRP N310 (PyUHD)', variable=self.src_mode, value='uhd',
                        state=tk.NORMAL if _HAS_UHD else tk.DISABLED).grid(row=0, column=0, sticky=tk.W)
        if not _HAS_UHD:
            ttk.Label(sf, text='(未检测到 PyUHD)', foreground='#a00').grid(row=0, column=1, sticky=tk.W)
        ttk.Radiobutton(sf, text='DAT 回放', variable=self.src_mode, value='dat').grid(row=1, column=0, sticky=tk.W)
        ttk.Button(sf, text='选择 .dat', command=self.pick_dat).grid(row=1, column=1, padx=4)
        self.dat_lbl = ttk.Label(sf, text='未选择')
        self.dat_lbl.grid(row=1, column=2, sticky=tk.W)
        self.dat_path: str | None = None

        uf = ttk.Frame(sf)
        uf.grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))
        ttk.Label(uf, text='N310 IP:').pack(side=tk.LEFT)
        self.addr_var = tk.StringVar(value=N310_DEFAULT.addr)
        ttk.Entry(uf, textvariable=self.addr_var, width=14).pack(side=tk.LEFT, padx=4)
        ttk.Label(uf, text='中心频率 GHz:').pack(side=tk.LEFT, padx=(8, 0))
        self.freq_var = tk.StringVar(value='2.4375')
        ttk.Entry(uf, textvariable=self.freq_var, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Label(uf, text='增益 dB:').pack(side=tk.LEFT, padx=(8, 0))
        self.gain_var = tk.StringVar(value=str(int(N310_DEFAULT.gain)))
        ttk.Entry(uf, textvariable=self.gain_var, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Label(uf, text='天线:').pack(side=tk.LEFT, padx=(8, 0))
        self.ant_var = tk.StringVar(value=N310_DEFAULT.antenna)
        ttk.Combobox(uf, textvariable=self.ant_var, width=8, values=('TX/RX', 'RX2')).pack(side=tk.LEFT, padx=4)

        uf2 = ttk.Frame(sf)
        uf2.grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        ttk.Label(
            uf2,
            text='N310 万兆: PC 设 192.168.20.1/24 MTU9000；千兆口 192.168.10.1；先 uhd_find_devices',
            foreground='#555',
        ).pack(side=tk.LEFT)

        # 控制
        cf = ttk.Frame(main)
        cf.pack(fill=tk.X, **pad)
        self.start_btn = ttk.Button(cf, text='开始实时检测', command=self.toggle_run)
        self.start_btn.pack(side=tk.LEFT)
        self.status = ttk.Label(cf, text='就绪')
        self.status.pack(side=tk.LEFT, padx=12)

        ttk.Label(
            main,
            text=(
                f'每 {DEFAULT_PREPROCESS.segment_length}s ({DEFAULT_PREPROCESS.samples_per_segment / 1e6:.1f}M 样点) '
                f'→ STFT {DEFAULT_PREPROCESS.crop_size}×{DEFAULT_PREPROCESS.time_size} → Z-score → S3R 或 ONNX 推断'
            ),
            foreground='#555',
        ).pack(anchor=tk.W, **pad)

        rf = ttk.LabelFrame(main, text='实时结果', padding=8)
        rf.pack(fill=tk.BOTH, expand=True, **pad)
        self.result = tk.Text(rf, height=18, font=(LOG_FONT, 11), wrap=tk.WORD)
        self.result.pack(fill=tk.BOTH, expand=True)

    def load_model(self):
        path = filedialog.askdirectory(title='选择 S3R 训练目录或 ONNX 分类目录')
        if not path:
            return
        self.status.config(text='加载模型…')
        self.model_btn.config(state=tk.DISABLED)
        self.start_btn.config(state=tk.DISABLED)

        def work():
            err = None
            det = None
            try:
                det = load_detector(path)
            except Exception as exc:
                err = exc

            def done():
                self.model_btn.config(state=tk.NORMAL)
                self.start_btn.config(state=tk.NORMAL)
                if err:
                    messagebox.showerror('失败', str(err))
                    self.status.config(text='加载失败')
                    return
                self.detector = det
                self.model_lbl.config(
                    text=f"{os.path.basename(path)}  |  {len(det.known_classes)} 类"
                )
                self.status.config(text='模型已加载')

            return done

        run_task(self.root, work)

    def pick_dat(self):
        p = filedialog.askopenfilename(filetypes=[('DAT', '*.dat'), ('All', '*.*')])
        if p:
            self.dat_path = p
            self.dat_lbl.config(text=os.path.basename(p))
            self.src_mode.set('dat')

    def _on_close(self):
        if self._running:
            self._stop_run()
        self.root.destroy()

    def _show_results(self):
        error = None
        while self._events:
            pred, elapsed_ms = self._events.popleft()
            if isinstance(pred, Exception) or pred is None:
                error = pred if pred is not None else RuntimeError('推断失败')
                self.result.insert(tk.END, f'[错误] {error}\n')
            else:
                self.result.insert(tk.END, f'{prediction_line(pred)}  latency={elapsed_ms:.0f}ms\n')
                self.status.config(text=f'运行中 — 最近 {elapsed_ms:.0f} ms/帧')
            self.result.see(tk.END)
        return error

    def toggle_run(self):
        if self._running:
            self._stop_run()
            return
        if self.detector is None:
            messagebox.showwarning('提示', '请先加载模型')
            return

        mode = self.src_mode.get()
        if mode == 'dat' and not self.dat_path:
            messagebox.showwarning('提示', '请选择 .dat 文件')
            return

        results = self._events = deque()
        pipeline = rt.RealtimeS3RPipeline(
            self.detector, on_result=lambda pred, ms: results.append((pred, ms)),
        )

        def refresh():
            if self.pipeline is not pipeline or not self._running:
                return
            error = self._show_results() or getattr(self.source, 'error', None)
            if error:
                self._stop_run()
                messagebox.showerror('检测失败', str(error))
                return
            self.root.after(100, refresh)

        self.pipeline = pipeline
        self.pipeline.start()

        try:
            if mode == 'uhd':
                cfg = rt.USRPConfig(
                    addr=self.addr_var.get().strip(),
                    centre_freq=float(self.freq_var.get()) * 1e9,
                    gain=float(self.gain_var.get()),
                    antenna=self.ant_var.get().strip(),
                )
                if sys.platform == 'darwin':
                    cfg.recv_frame_size = 0
                self.source = rt.UHDReceiver(cfg, self.pipeline)
            else:
                self.source = rt.DatReplayer(self.dat_path, self.pipeline)
            self.source.start()
        except Exception as exc:
            self.pipeline.stop()
            self.pipeline = self.source = None
            messagebox.showerror('启动失败', str(exc))
            return

        self._running = True
        self.root.after(100, refresh)
        self.model_btn.config(state=tk.DISABLED)
        self.start_btn.config(text='停止')
        self.result.insert(tk.END, f'--- 开始 ({mode}) ---\n')
        self.status.config(text='运行中…')

    def _stop_run(self):
        self._running = False
        stats = self.source.stop() if self.source else None
        if self.pipeline:
            stats = self.pipeline.stop() or stats
            self._show_results()
            summary = session_summary(getattr(rt, 'transport', None), stats, self.source)
            self.result.insert(tk.END, summary)
            self.result.see(tk.END)
        self.pipeline = self.source = None
        self.model_btn.config(state=tk.NORMAL)
        self.start_btn.config(text='开始实时检测')
        self.status.config(text='已停止')
        self.result.insert(tk.END, '--- 停止 ---\n')


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, 'reconfigure'):
            try:
                s.reconfigure(encoding='utf-8', errors='replace')
            except Exception:
                pass
    root = tk.Tk()
    configure_tk_cjk(root)
    USRPRealtimeApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
