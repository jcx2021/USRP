"""Batch-one measurement with bounded queues and explicit scheduled arrivals."""

from queue import Empty, Full, Queue, SimpleQueue
from threading import Event, Thread
from time import perf_counter_ns

import numpy as np

from .cfr_dmn_detector import PERIOD_NS
from .cfr_dmn_pacer import DeadlinePacer


def quantiles_ns(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    p50, p95, p99 = np.percentile(values / 1e6, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}


def serial(detector, frames, count):
    rows = []
    for index in range(count):
        source_index = index % len(frames)
        start = perf_counter_ns()
        detector.predict_iq(frames[source_index])
        rows.append({"index": index, "source_index": source_index, "start_ns": start,
                     "done_ns": perf_counter_ns()})
    return rows


def overlap(detector, frames, *, mode, count=None, seconds=None, queue_depth=2, abort=None,
            timed_layout="overlap", pacer=None):
    """Run an overlapped pipeline or pace one complete inference on a single thread."""
    if mode not in ("timed", "saturated") or (count is None) == (seconds is None):
        raise ValueError("specify a timed or saturated phase with either a count or a duration")
    if mode == "timed" and count is None:
        raise ValueError("timed replay needs a fixed arrival count")
    if timed_layout not in ("overlap", "single"):
        raise ValueError("timed layout must be overlap or single")
    single = mode == "timed" and timed_layout == "single"
    fields = Queue(maxsize=queue_depth)
    arrivals = Queue(maxsize=queue_depth) if mode == "timed" else None
    owns_pacer = mode == "timed" and pacer is None
    if owns_pacer:
        pacer = DeadlinePacer()
    stop, errors = Event(), SimpleQueue()
    sentinel = object()
    completed, dropped = [], []
    origin = perf_counter_ns() + (20_000_000 if mode == "timed" else 0)
    until = origin + int(seconds * 1e9) if seconds is not None else None

    def put(queue, item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.01)
                return
            except Full:
                continue

    def get(queue):
        while not stop.is_set():
            try:
                return queue.get(timeout=0.01)
            except Empty:
                continue
        return sentinel

    def pace():
        for index in range(count):
            due = origin + index * PERIOD_NS
            pacer.wait(due, stop)
            if stop.is_set():
                return
            row = {"index": index, "source_index": index % len(frames),
                   "scheduled_ns": due, "offered_ns": perf_counter_ns()}
            try:
                arrivals.put_nowait(row)
            except Full:
                dropped.append(dict(row, status="arrival_queue_full"))
        put(arrivals, sentinel)

    def frontend():
        if detector.frontend_name == "mlx":
            import mlx.core as mx

        index = 0
        while not stop.is_set():
            if arrivals is not None:
                row = get(arrivals)
                if row is sentinel:
                    break
            else:
                now = perf_counter_ns()
                if ((count is not None and index >= count) or (until is not None and now >= until)
                        or (abort is not None and abort.is_set())):
                    break
                row = {"index": index, "offered_ns": now}
                index += 1
            source_index = row["index"] % len(frames)
            row.update(source_index=source_index, start_ns=perf_counter_ns())
            field = detector.coherent_field(frames[source_index])
            if detector.frontend_name == "mlx":
                # Materialize on the producer thread before handing off the device array.
                mx.eval(field)
            row["field_ready_ns"] = perf_counter_ns()
            put(fields, (row, field))
        put(fields, sentinel)

    def protected(target):
        try:
            target()
        except BaseException as error:
            errors.put(error)
            stop.set()

    threads = []
    if not single:
        threads.append(Thread(target=protected, args=(frontend,), name="CFR-DMN frontend"))
    if arrivals is not None:
        threads.append(Thread(target=protected, args=(pace,), name="CFR-DMN arrival clock"))
    started = []
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
        while (item := get(arrivals if single else fields)) is not sentinel:
            if single:
                row = item
                row["start_ns"] = perf_counter_ns()
                detector.predict_iq(frames[row["source_index"]])
            else:
                row, field = item
                row["backend_start_ns"] = perf_counter_ns()
                detector.predict_field(field)
            row.update(done_ns=perf_counter_ns(), status="completed")
            completed.append(row)
    finally:
        stop.set()
        for thread in started:
            thread.join()
        if owns_pacer:
            pacer.close()
    if not errors.empty():
        raise errors.get()
    if count is not None and len(completed) + len(dropped) != count:
        raise RuntimeError("pipeline lost frame accounting")
    return sorted(completed + dropped, key=lambda row: row["index"]), origin


def timing_summary(rows):
    done = [row for row in rows if "done_ns" in row]
    received = [row for row in rows if "scheduled_ns" in row]
    completions = [row["done_ns"] for row in done]
    response = [row["done_ns"] - row["scheduled_ns"] for row in done if "scheduled_ns" in row]
    summary = {
        "offered_frames": len(rows), "completed_frames": len(done), "dropped_frames": len(rows) - len(done),
        "start_to_decision_ms": quantiles_ns([row["done_ns"] - row["start_ns"] for row in done]),
        "output_period_ms": quantiles_ns(np.diff(completions)),
        "output_frames_per_s": ((len(done) - 1) * 1e9 / (completions[-1] - completions[0])
                                if len(done) > 1 else None),
    }
    if done and "field_ready_ns" in done[0]:
        summary.update(
            frontend_ms=quantiles_ns([row["field_ready_ns"] - row["start_ns"] for row in done]),
            backend_ms=quantiles_ns([row["done_ns"] - row["backend_start_ns"] for row in done]),
            stage_queue_ms=quantiles_ns([row["backend_start_ns"] - row["field_ready_ns"] for row in done]),
        )
    if received:
        late = sum(delay > PERIOD_NS for delay in response)
        p = quantiles_ns(response)
        summary.update(
            scheduled_to_offer_ms=quantiles_ns([row["offered_ns"] - row["scheduled_ns"] for row in received]),
            scheduled_to_start_ms=quantiles_ns([row["start_ns"] - row["scheduled_ns"] for row in done]),
            arrival_queue_ms=quantiles_ns([row["start_ns"] - row["offered_ns"] for row in done]),
            scheduled_to_decision_ms=p,
            completed_over_50ms=late,
            deadline_misses_including_drops=late + len(rows) - len(done),
            deadline_denominator=len(rows),
            passes_50ms_p99_and_zero_drops=p is not None and p["p99"] < 50.0 and len(rows) == len(done),
        )
    else:
        summary["start_to_decision_over_50ms"] = sum(row["done_ns"] - row["start_ns"] > PERIOD_NS for row in done)
    return summary
