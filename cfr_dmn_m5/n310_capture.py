"""Capture one timestamp-checked N310 DAT with the existing UHD Python."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np

# Also support running this file directly from an existing station script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cfr_dmn_m5"


def run_capture(args):
    if args.station is None:
        from usrp_detector import n310_stream as rx
    else:
        # Legacy option for an independently installed station.
        sys.path.insert(0, str(args.station.resolve()))
        try:
            import n310_stream as rx
        finally:
            sys.path.pop(0)
    uhd = rx.uhd

    if uhd is None:
        raise RuntimeError("需要包含 PyUHD 3.15 的 Python 环境，详见 docs/macos.md")
    cfg = rx.N310Config(addr=args.addr, centre_freq=args.center_hz, gain=args.gain_db,
                        rx_channel=args.channel, rx_subdev_spec=args.subdev, antenna=args.antenna)
    if sys.platform == "darwin" and hasattr(cfg, "recv_frame_size"):
        cfg.recv_frame_size = 0  # Let UHD negotiate the frame length for this adapter.
    out_count = args.frames * 3_000_000
    raw = np.empty(args.frames * 3_072_000, dtype=np.complex64)
    opened = rx._open_rx_stream(cfg)
    device, stream, channel, buffer, metadata = opened[:5]
    # Older UHD 3.15 stations do not return a sixth value.
    rate = float(opened[5] if len(opened) == 6 else device.get_rx_rate(channel))
    if not np.isfinite(rate) or abs(rate - 61_440_000) > 0.5:
        raise RuntimeError(f"N310 returned {rate:g} samples/s; expected 61440000")
    sleep(0.2)
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    cmd.stream_now = True
    first_tick, pos, packets = None, 0, 0
    start = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    stream.issue_stream_cmd(cmd)
    try:
        while pos < raw.size:
            count = stream.recv(buffer, metadata)
            if metadata.error_code != uhd.types.RXMetadataErrorCode.none:
                raise RuntimeError(f"RX failed at raw sample {pos}: {metadata.strerror()}")
            if getattr(metadata, "out_of_sequence", False):
                raise RuntimeError(f"out-of-sequence RX at raw sample {pos}")
            if count <= 0 or not getattr(metadata, "has_time_spec", False) or getattr(metadata, "time_spec", None) is None:
                raise RuntimeError(f"missing samples or hardware timestamp at raw sample {pos}")
            tick = metadata.time_spec.to_ticks(rate)
            if first_tick is None:
                first_tick = tick
            if tick != first_tick + pos:
                raise RuntimeError(f"non-contiguous hardware timestamp at raw sample {pos}: {tick}")
            take = min(count, raw.size - pos)
            raw[pos:pos + take] = buffer[:take]
            pos += take
            packets += 1
    finally:
        stream.issue_stream_cmd(uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont))
    wall_s = perf_counter() - start
    iq = rx.resample_hw_to_60mhz(raw, out_count)
    if len(iq) != out_count:
        raise RuntimeError("resampled capture has the wrong length")
    with args.out.open("xb") as output:
        iq.astype("<c8", copy=False).tofile(output)
    with args.out.open("rb") as source:
        digest = sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "source": "N310 receive-only timestamp-checked capture", "capture_file": args.out.name,
        "capture_started_utc": started_at,
        "sha256": digest.hexdigest(), "format": "float32 little-endian interleaved I/Q", "actual_rx_rate_hz": rate,
        "sample_rate_hz": 60_000_000, "resample_up": 125, "resample_down": 128,
        "raw_samples": pos, "dat_samples": len(iq), "segment_samples": 3_000_000,
        "first_rx_sample_tick": first_tick, "last_rx_sample_tick": first_tick + pos - 1,
        "recv_calls": packets, "rx_errors": 0, "timestamp_gaps": 0, "capture_wall_s": wall_s,
        "center_hz": cfg.centre_freq, "gain_db": cfg.gain, "antenna": cfg.antenna,
        "rx_channel": channel, "rx_subdev_spec": cfg.rx_subdev_spec, "capture_note": args.note,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", type=Path, help="optional external directory containing n310_stream.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--addr", default="192.168.20.2")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--center-hz", type=float, default=2.4375e9)
    parser.add_argument("--gain-db", type=float, default=50.0)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--subdev", default="A:0")
    parser.add_argument("--antenna", default="TX/RX")
    parser.add_argument("--note", default="", help="capture ID or operator note identifying the recorded session")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".dat" or not 1 <= args.frames <= 40:
        parser.error("capture must be a new .dat file of 1 to 40 frames")
    stamp = args.out.with_suffix(args.out.suffix + ".json")
    if args.out.exists() or stamp.exists():
        parser.error("choose a new output DAT name")
    if args.station is not None and not (args.station / "n310_stream.py").is_file():
        parser.error("--station must contain n310_stream.py")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = run_capture(args)
    except Exception as error:
        with stamp.open("x", encoding="utf-8") as target:
            json.dump({"status": "failed", "error": str(error)}, target, indent=2)
        raise
    with stamp.open("x", encoding="utf-8") as target:
        json.dump(dict(report, status="complete"), target, indent=2, ensure_ascii=False)
    print(stamp)


if __name__ == "__main__":
    main()
