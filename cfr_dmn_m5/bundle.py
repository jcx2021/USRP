"""Locate external resources before initializing a model or starting a benchmark."""

import os
from pathlib import Path


BUNDLE_HELP = "私有模型资源目录，默认读取环境变量 CFR_DMN_BUNDLE"


def require_bundle(bundle_dir, backends, *, reference=False):
    location = bundle_dir or os.environ.get("CFR_DMN_BUNDLE")
    files = ["manifest.json", "gallery_cfr_dmn.npz"]
    if "mlx" in backends:
        files.extend(("encoder_cfr_dmn_mlx.json", "encoder_cfr_dmn_mlx.npz"))
    if "cpu" in backends or "coreml" in backends:
        files.append("encoder_cfr_dmn.onnx")
    if reference:
        files.append("reference/expected.json")
    root = Path(location).expanduser().resolve() if location else None
    missing = [name for name in files if root is None or not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "缺少 CFR-DMN 外部资源 " + ", ".join(missing)
            + "。请用 --bundle、CFR_DMN_BUNDLE 或 Python 的 bundle_dir 指定目录，详见 docs/macos.md。"
        )
    return root
