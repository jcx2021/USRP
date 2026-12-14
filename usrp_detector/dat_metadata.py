"""Check frame boundaries before processing recordings with discontinuities."""

import json
from pathlib import Path


def read_capture(path, sample_rate, frame_samples):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".json")
    overflow = path.with_suffix(".overflow.json")
    if sidecar.is_file():
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or record.get("status") != "complete"
                or record.get("sample_rate_hz") != sample_rate
                or record.get("dat_samples") != path.stat().st_size // 8):
            raise ValueError(f"DAT metadata does not match {path.name}")
        if record.get("mode") != "record" or record.get("rx_contiguous") is True:
            return record
        recorded = record.get("segment_samples")
    elif overflow.is_file():
        legacy = json.loads(overflow.read_text(encoding="utf-8"))
        recorded = round(legacy.get("segment_sec", 0) * sample_rate)
        record = None
    else:
        return None
    if not isinstance(recorded, int) or recorded <= 0 or recorded % frame_samples:
        raise ValueError("录制含断点，请按录制段边界对齐模型片段，避免跨断点推理")
    return record
