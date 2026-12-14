"""macOS 上补上中文字体。Windows 的 Segoe UI / Consolas 和 Matplotlib 默认字体没有汉字，界面和频谱图会显示成方框。"""

from __future__ import annotations

import sys
import tkinter as tk
import tkinter.font as tkfont

# Heiti SC 同时有汉字和 ▶ ■。PingFang SC 没有这两个符号，按钮会变成方框。
_UI_CANDIDATES = ("Heiti SC", "PingFang SC", "Hiragino Sans GB", "Songti SC", "Arial Unicode MS")
_MONO_CANDIDATES = ("Menlo", "Monaco", "Courier New")
# 图中：英文和数字用 Times New Roman，缺的汉字回落到宋体（macOS 的 Songti SC）。
_MPL_FAMILIES = ("Times New Roman", "Songti SC")

UI_FONT = "Heiti SC" if sys.platform == "darwin" else "Segoe UI"
LOG_FONT = UI_FONT if sys.platform == "darwin" else "Consolas"


def configure_matplotlib_cjk() -> None:
    if sys.platform != "darwin":
        return
    import matplotlib

    matplotlib.rcParams["font.family"] = list(_MPL_FAMILIES)
    matplotlib.rcParams["axes.unicode_minus"] = False


def configure_tk_cjk(root: tk.Misc) -> tuple[str, str]:
    """把 Tk 默认字体改成系统里实际存在的中文字体。返回 (界面字体, 等宽字体)。"""
    if sys.platform != "darwin":
        return UI_FONT, LOG_FONT
    families = set(tkfont.families(root))
    ui = next((name for name in _UI_CANDIDATES if name in families), "Helvetica")
    mono = next((name for name in _MONO_CANDIDATES if name in families), "Courier")
    for name in (
        "TkDefaultFont",
        "TkTextFont",
        "TkHeadingFont",
        "TkMenuFont",
        "TkCaptionFont",
        "TkSmallCaptionFont",
        "TkIconFont",
        "TkTooltipFont",
    ):
        try:
            tkfont.nametofont(name).configure(family=ui)
        except tk.TclError:
            pass
    try:
        tkfont.nametofont("TkFixedFont").configure(family=mono)
    except tk.TclError:
        pass
    return ui, mono
