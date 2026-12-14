"""Replay a station DAT in chunks through the bounded CFR-DMN I/Q ring."""

import argparse
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread
from time import perf_counter_ns

# Also support running this file directly from an existing station script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cfr_dmn_m5"

from .bundle import BUNDLE_HELP, require_bundle
from .bench_m5 import COMBINATIONS, make_detector, save, signed_dat
from .bench_pipeline import quantiles_ns
from .cfr_dmn_detector import FRAME_SAMPLES, N310_RATE, PERIOD_NS
from .cfr_dmn_pacer import DeadlinePacer, PACING_CHOICES
from .iq_ring import IQRingBuffer, open_dat


DEFAULT_WARMUP_FRAMES = 4


def replay(detector, iq, count, chunk_samples, capacity, pacer=None, *,
           warmup_frames=DEFAULT_WARMUP_FRAMES, pacer_mode="auto"):
    if warmup_frames < 0 or chunk_samples < 1 or (count is not None and count < 0):
        raise ValueError("invalid DAT replay frame or chunk count")
    startup_begin = perf_counter_ns()
    owns_pacer = pacer is None
    with (DeadlinePacer(pacer_mode) if owns_pacer else nullcontext(pacer)) as active_pacer:
        setup_ms = (perf_counter_ns() - startup_begin) / 1e6 if owns_pacer else None
        return _replay(detector, iq, count, chunk_samples, capacity, active_pacer, warmup_frames,
                       startup_begin, setup_ms)


def _replay(detector, iq, count, chunk_samples, capacity, pacer, warmup_frames, startup_begin, setup_ms):
    segment_samples = FRAME_SAMPLES[N310_RATE]
    sample_limit = min(len(iq), count * segment_samples) if count is not None else len(iq)
    expected_frames, expected_tail = divmod(sample_limit, segment_samples)
    allocation_start = perf_counter_ns()
    ring = IQRingBuffer(segment_samples, capacity)
    allocation_ms = (perf_counter_ns() - allocation_start) / 1e6

    before_warmup = ring.stats()
    warmup_rows = []
    warmup_start = perf_counter_ns()
    for index in range(warmup_frames if expected_frames else 0):
        slot_index = index % capacity
        copy_start = perf_counter_ns()
        with ring.warmup_slot(iq[:segment_samples], slot_index) as frame:
            inference_start = perf_counter_ns()
            detector.predict_iq(frame)
            done = perf_counter_ns()
        warmup_rows.append({"index": index, "slot_index": slot_index, "source_dat_frame": 0,
                            "copy_and_view_ms": (inference_start - copy_start) / 1e6,
                            "inference_ms": (done - inference_start) / 1e6})
    warmup_ms = (perf_counter_ns() - warmup_start) / 1e6 if warmup_rows else 0.0
    after_warmup = ring.stats()
    if before_warmup != after_warmup:
        raise RuntimeError("warm-up changed DAT ring accounting")

    stop = Event()
    errors, rows, pushes = [], [], []

    def producer():
        try:
            for start in range(0, sample_limit, chunk_samples):
                end = min(start + chunk_samples, sample_limit)
                pacer.wait(clock + end * 1_000_000_000 // N310_RATE, stop)
                if stop.is_set():
                    break
                t0 = perf_counter_ns()
                ring.push(iq[start:end])
                pushes.append(perf_counter_ns() - t0)
        except Exception as error:
            errors.append(error)
        finally:
            ring.close()

    worker = Thread(target=producer, name="N310 DAT replay")
    clock_armed = perf_counter_ns()
    clock = clock_armed + 20_000_000
    started = False
    try:
        worker.start()
        started = True
        while True:
            with ring.acquire() as frame:
                if frame is None:
                    break
                inference_start = perf_counter_ns()
                result = detector.predict_iq(frame.iq)
                done = perf_counter_ns()
                scheduled = clock + (frame.index + 1) * PERIOD_NS
                rows.append(dict(asdict(result), decision=result.decision, dat_frame=frame.index,
                                 start_sample=frame.index * segment_samples,
                                 scheduled_complete_ns=scheduled, ring_frame_ready_ns=frame.ready_ns,
                                 inference_start_ns=inference_start, done_ns=done))
    finally:
        stop.set()
        if started:
            worker.join()
    if errors:
        raise errors[0]
    stats = ring.stats()
    if (stats["complete_input_frames"] != expected_frames or stats["incomplete_tail_samples"] != expected_tail
            or len(rows) + stats["buffer_dropped_frames"] != expected_frames):
        raise RuntimeError("DAT replay frame accounting failed")
    first_frame = {"status": "dropped" if expected_frames else "no_complete_frame", "dat_frame": 0, "start_sample": 0}
    if rows and rows[0]["dat_frame"] == 0:
        first = rows[0]
        first_frame.update(status="completed",
                           inference_ms=(first["done_ns"] - first["inference_start_ns"]) / 1e6,
                           scheduled_to_decision_ms=(first["done_ns"] - first["scheduled_complete_ns"]) / 1e6,
                           scheduled_to_ring_ready_ms=(first["ring_frame_ready_ns"] - first["scheduled_complete_ns"]) / 1e6,
                           ring_ready_to_start_ms=(first["inference_start_ns"] - first["ring_frame_ready_ns"]) / 1e6)

    stats["first_frame"] = first_frame
    stats["startup"] = {"pacer_setup_ms": setup_ms, "ring_allocation_ms": allocation_ms,
                        "warmup_frames_requested": warmup_frames, "warmup_frames": len(warmup_rows),
                        "warmup_ms": warmup_ms, "warmup_rows": warmup_rows,
                        "input_before_warmup": before_warmup, "input_after_warmup": after_warmup,
                        "expected_dat_frames": expected_frames, "expected_tail_samples": expected_tail,
                        "pre_clock_setup_ms": (clock_armed - startup_begin) / 1e6,
                        "dat_clock_origin_ns": clock}
    responses = [row["done_ns"] - row["scheduled_complete_ns"] for row in rows]
    response_ms = quantiles_ns(responses)
    stats.update(completed_frames=len(rows), chunk_samples=chunk_samples, push_calls=len(pushes),
                 chunk_push_ms=quantiles_ns(pushes), scheduled_complete_to_decision_ms=response_ms,
                 scheduled_to_ring_ready_ms=quantiles_ns([row["ring_frame_ready_ns"] - row["scheduled_complete_ns"] for row in rows]),
                 ring_ready_to_inference_start_ms=quantiles_ns([row["inference_start_ns"] - row["ring_frame_ready_ns"] for row in rows]),
                 ring_frame_ready_to_decision_ms=quantiles_ns([row["done_ns"] - row["ring_frame_ready_ns"] for row in rows]),
                 deadline_misses_including_drops=sum(value > PERIOD_NS for value in responses) + stats["buffer_dropped_frames"],
                 deadline_denominator=stats["complete_input_frames"], pacing_clock=pacer.name,
                 pacer_fallback_reason=getattr(pacer, "fallback_reason", None),
                 passes_50ms_p99_and_zero_drops=(response_ms is not None and response_ms["p99"] < 50.0
                                                 and stats["buffer_dropped_frames"] == 0))
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat", type=Path)
    parser.add_argument("--bundle", type=Path, help=BUNDLE_HELP)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--combination", choices=COMBINATIONS, default="mlx:mlx")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--chunk-samples", type=int, default=65_536)
    parser.add_argument("--ring-frames", type=int, default=4)
    parser.add_argument("--warmup-frames", type=int, default=DEFAULT_WARMUP_FRAMES,
                        help="pre-clock in-ring inferences on DAT frame 0; use 0 for the cold control")
    parser.add_argument("--pacer", choices=PACING_CHOICES, default="auto")
    parser.add_argument("--mlx-readout", choices=("optimized", "frozen"), default="optimized")
    parser.add_argument("--mlx-unpacked-output", action="store_true")
    parser.add_argument("--require-realtime", action="store_true")
    args = parser.parse_args()
    if min(args.chunk_samples, args.ring_frames) < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("chunk length and frame counts must be positive")
    if args.warmup_frames < 0:
        parser.error("--warmup-frames must be nonnegative")
    if args.out.exists() or args.out.resolve() == args.dat.resolve().with_suffix(args.dat.suffix + ".json"):
        parser.error("choose a new output JSON path")
    try:
        bundle = require_bundle(args.bundle, {args.combination.split(":")[1]})
        iq = open_dat(args.dat)
        if len(iq) < FRAME_SAMPLES[N310_RATE]:
            parser.error("DAT contains fewer than 3,000,000 samples")
        source = signed_dat(args.dat)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report = {"source": source, "mode": "chunk-paced 60 MS/s DAT replay",
              "sample_rate_hz": N310_RATE, "segment_samples": FRAME_SAMPLES[N310_RATE],
              "combination": args.combination, "ring_capacity_frames": args.ring_frames}
    detector = make_detector(bundle, args.combination, N310_RATE, mlx_readout=args.mlx_readout,
                             mlx_packed_output=not args.mlx_unpacked_output)
    report["readout"] = detector.readout_name
    report["pacer_requested"] = args.pacer
    report["frames"], report["summary"] = replay(detector, iq, args.max_frames, args.chunk_samples, args.ring_frames,
                                                  warmup_frames=args.warmup_frames, pacer_mode=args.pacer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(args.out)
    return int(args.require_realtime and not report["summary"]["passes_50ms_p99_and_zero_drops"])


if __name__ == "__main__":
    raise SystemExit(main())
