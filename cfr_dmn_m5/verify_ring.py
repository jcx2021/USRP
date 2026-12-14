"""Check ring boundaries, warmup, leases, overflow accounting and chunk-copy cost."""

import argparse
import sys
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from threading import Semaphore, Thread
from time import perf_counter_ns, sleep
from unittest.mock import patch

import numpy as np

# Also support running this file directly from an existing station script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cfr_dmn_m5"

from .bench_m5 import save
from .bench_pipeline import overlap, quantiles_ns, timing_summary
from .cfr_dmn_detector import N310_RATE, PERIOD_NS, Prediction
from .iq_ring import IQRingBuffer, open_dat
from . import n310_replay


def check_boundaries(tmp):
    path = Path(tmp) / "test.dat"
    original = np.arange(37, dtype=np.float32).astype(np.complex64) * (1 - 2j)
    original.astype("<c8").tofile(path)
    iq = open_dat(path)
    np.testing.assert_array_equal(original, iq)
    ring = IQRingBuffer(5, 2)
    ring.push(iq[:7])
    with ring.acquire() as held:
        assert held.index == 0 and not held.iq.flags.writeable
        worker = Thread(target=ring.push, args=(iq[7:17],))
        worker.start()
        worker.join()
        np.testing.assert_array_equal(held.iq, iq[:5])
    with ring.acquire() as frame:
        assert frame.index == 1
        np.testing.assert_array_equal(frame.iq, iq[5:10])
    ring.push(iq[17:27])
    with ring.acquire() as frame:
        assert frame.index == 4
        np.testing.assert_array_equal(frame.iq, iq[20:25])
    ring.close()
    with ring.acquire() as frame:
        assert frame is None
    assert ring.stats() == {"complete_input_frames": 5, "buffer_dropped_frames": 2,
                            "incomplete_tail_samples": 2, "queued_frames": 0}


def address(iq):
    return iq.__array_interface__["data"][0]


def check_warmup_slots():
    sample_count = 5
    ring = IQRingBuffer(sample_count)
    inputs = np.arange(20, dtype=np.float32).reshape(4, sample_count) * np.complex64(1 + 2j)
    initial = ring.stats()
    addresses = []
    for i, samples in enumerate(inputs):
        with ring.warmup_slot(samples, i) as view:
            assert not view.flags.writeable
            np.testing.assert_array_equal(view, samples)
            addresses.append(address(view))
        assert ring.stats() == initial
    assert len(set(addresses)) == 4

    # Allocate a real slot with only part of a frame, before any frame is counted.
    ring.push(inputs[0][:1])
    try:
        with ring.warmup_slot(inputs[0], 0):
            raise AssertionError("warmup was allowed after acquisition started")
    except RuntimeError:
        pass
    assert ring.stats() == initial

    ring.push(inputs[0][1:])
    for i, samples in enumerate(inputs):
        if i:
            ring.push(samples)
        with ring.acquire() as frame:
            assert frame.index == i and address(frame.iq) == addresses[i]
            np.testing.assert_array_equal(frame.iq, samples)
    ring.close()
    assert ring.stats() == {"complete_input_frames": 4, "buffer_dropped_frames": 0,
                            "incomplete_tail_samples": 0, "queued_frames": 0}


class ReplayPacer:
    name = "test_synchronized_pacer"

    def __init__(self, completed):
        self.completed = completed
        self.targets = []

    def wait(self, target_ns, stop=None):
        # The producer cannot overrun the consumer even for five-sample frames.
        if self.targets and not self.completed.acquire(timeout=5):
            raise RuntimeError("test consumer did not finish the previous frame")
        self.targets.append(target_ns)


class ReplayDetector:
    def __init__(self, warmup_frames, completed):
        self.warmup_frames = warmup_frames
        self.completed = completed
        self.calls = []

    def predict_iq(self, iq):
        assert not iq.flags.writeable
        self.calls.append((address(iq), iq.copy(), perf_counter_ns()))
        if len(self.calls) > self.warmup_frames:
            self.completed.release()
        return Prediction(False, None, None, 0, "reference", 3.0, 1.0, 2.0, 0.0)


def check_replay_warmup(tmp):
    sample_count, frame_count = 5, 6
    samples = np.arange(sample_count * frame_count, dtype=np.float32) * np.complex64(1 - 2j)
    expected_frames = samples.reshape(frame_count, sample_count)
    path = Path(tmp) / "warmup_replay.dat"
    samples.astype("<c8").tofile(path)
    iq = open_dat(path).copy()
    mock_rate = sample_count * 20
    results = {}
    for warmup_count in (0, 4):
        completed = Semaphore(0)
        detector = ReplayDetector(warmup_count, completed)
        pacer = ReplayPacer(completed)
        with patch.object(n310_replay, "N310_RATE", mock_rate), patch.object(
            n310_replay, "FRAME_SAMPLES", {mock_rate: sample_count}
        ):
            rows, stats = n310_replay.replay(detector, iq, frame_count, sample_count, 4,
                                             pacer=pacer, warmup_frames=warmup_count)

        warmups = detector.calls[:warmup_count]
        streamed = detector.calls[warmup_count:]
        assert len(warmups) == warmup_count and len(streamed) == frame_count
        assert len(rows) == stats["completed_frames"] == stats["complete_input_frames"] == frame_count
        assert stats["deadline_denominator"] == frame_count and stats["buffer_dropped_frames"] == 0
        assert [row["dat_frame"] for row in rows] == list(range(frame_count))
        assert [row["start_sample"] for row in rows] == list(range(0, len(iq), sample_count))
        assert [row["scheduled_complete_ns"] for row in rows] == pacer.targets
        assert np.all(np.diff(pacer.targets) == PERIOD_NS)
        for expected_samples, (_, observed_samples, _) in zip(expected_frames, streamed, strict=True):
            np.testing.assert_array_equal(observed_samples, expected_samples)
        for _, observed_samples, sample_time in warmups:
            np.testing.assert_array_equal(observed_samples, expected_frames[0])
            assert sample_time <= pacer.targets[0] - PERIOD_NS

        if warmup_count:
            warm_addresses = [pointer for pointer, _, _ in warmups]
            stream_addresses = [pointer for pointer, _, _ in streamed[:warmup_count]]
            assert len(set(warm_addresses)) == 4
            assert warm_addresses == stream_addresses

        startup = stats["startup"]
        assert startup["warmup_frames"] == len(startup["warmup_rows"]) == warmup_count
        assert startup["input_before_warmup"] == startup["input_after_warmup"]
        assert not any(startup["input_after_warmup"].values())
        assert startup["expected_dat_frames"] == frame_count and startup["expected_tail_samples"] == 0
        assert startup["dat_clock_origin_ns"] == pacer.targets[0] - PERIOD_NS
        assert startup["pacer_setup_ms"] is None  # The test supplies an already-created pacer.
        assert startup["ring_allocation_ms"] >= 0 and startup["warmup_ms"] >= 0
        assert [(row["index"], row["slot_index"], row["source_dat_frame"]) for row in startup["warmup_rows"]] == [
            (i, i, 0) for i in range(warmup_count)
        ]
        first = stats["first_frame"]
        assert (first["status"], first["dat_frame"], first["start_sample"]) == ("completed", 0, 0)
        for name, end_key, start_key in (
            ("inference_ms", "done_ns", "inference_start_ns"),
            ("scheduled_to_decision_ms", "done_ns", "scheduled_complete_ns"),
            ("scheduled_to_ring_ready_ms", "ring_frame_ready_ns", "scheduled_complete_ns"),
            ("ring_ready_to_start_ms", "inference_start_ns", "ring_frame_ready_ns"),
        ):
            assert first[name] == (rows[0][end_key] - rows[0][start_key]) / 1e6
        results[str(warmup_count)] = {
            "warmup_calls": len(warmups), "streaming_calls": len(streamed),
            "warm_slots_reused": len(warmups), "first_dat_frame": first["dat_frame"],
            "first_dat_start_sample": first["start_sample"], "complete_input_frames": stats["complete_input_frames"],
        }
    return results


def copy_timing(segment_samples=3_000_000, frames=120, chunk_samples=65_536):
    iq = np.full(segment_samples, 0.2 + 0.1j, dtype=np.complex64)
    ring = IQRingBuffer(segment_samples)
    times = []
    for _ in range(frames):
        for offset in range(0, len(iq), chunk_samples):
            chunk = iq[offset:offset + chunk_samples]
            start = perf_counter_ns()
            ring.push(chunk)
            times.append(perf_counter_ns() - start)
        with ring.acquire() as frame:
            assert frame.iq.shape == iq.shape and frame.iq[0] == iq[0] and frame.iq[-1] == iq[-1]
    ring.close()
    return {"segment_samples": segment_samples, "max_chunk_samples": chunk_samples,
            "push_calls": len(times), "push_ms": quantiles_ns(times),
            "push_over_0_5_ms": sum(elapsed > 500_000 for elapsed in times),
            "max_push_ms": max(times) / 1e6, "ring": ring.stats()}


class Stub:
    frontend_name = "scipy"

    def coherent_field(self, iq):
        return iq

    def predict_field(self, field):
        sleep(0.1 if field else 0.001)

    def predict_iq(self, iq):
        self.predict_field(self.coherent_field(iq))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        check_boundaries(scratch)
        check_warmup_slots()
        replay_warmup = check_replay_warmup(scratch)
    saturated, _ = overlap(Stub(), [False], mode="saturated", count=12)
    timed, _ = overlap(Stub(), [True], mode="timed", count=18, queue_depth=1)
    single_fast, _ = overlap(Stub(), [False], mode="timed", count=18, timed_layout="single", queue_depth=1)
    single_slow, _ = overlap(Stub(), [True], mode="timed", count=18, timed_layout="single", queue_depth=1)
    saturated, timed = timing_summary(saturated), timing_summary(timed)
    single_fast, single_slow = timing_summary(single_fast), timing_summary(single_slow)
    assert saturated["completed_frames"] == 12 and not saturated["dropped_frames"]
    assert timed["offered_frames"] == 18 and timed["dropped_frames"] > 0
    assert timed["completed_over_50ms"] == timed["completed_frames"]
    assert single_fast["completed_frames"] == 18 and single_fast["passes_50ms_p99_and_zero_drops"]
    assert single_slow["dropped_frames"] > 0 and not single_slow["passes_50ms_p99_and_zero_drops"]
    assert single_slow["deadline_misses_including_drops"] == 18
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, {"platform": platform.platform(), "boundary_lease_overflow_and_matlab_format": "passed",
                    "warmup_slots_readonly_reuse_late_rejection": "passed", "mock_dat_warmup_replay": replay_warmup,
                    "ring_copy": copy_timing(), "stub_saturated": saturated, "stub_timed_overload": timed,
                    "stub_single_timed_fast": single_fast, "stub_single_timed_overload": single_slow})
    print(args.out)


if __name__ == "__main__":
    main()
