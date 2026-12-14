"""Verify frozen references and benchmark CFR-DMN on full 50 ms I/Q segments."""

import argparse
import sys
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from time import perf_counter_ns, sleep, time_ns
import traceback

import numpy as np

# Also support running this file directly from an existing station script.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "cfr_dmn_m5"

from usrp_detector.dat_metadata import read_capture

from .bundle import BUNDLE_HELP, require_bundle
from .bench_pipeline import overlap, quantiles_ns, serial, timing_summary
from .bench_thermal import ThermalSamples, command_output, sustained_windows
from .cfr_dmn_detector import CFRDMNDetector, FRAME_SAMPLES, N310_RATE, OFFICIAL_RATE
from .cfr_dmn_readout import THRESHOLD
from .cfr_dmn_pacer import DeadlinePacer, PACING_CHOICES
from .iq_ring import dat_frames, open_dat


COMBINATIONS = ("mlx:mlx", "vdsp:mlx", "vdsp:coreml", "scipy:cpu", "vdsp:cpu")


def save(path, data):
    temp = path.with_suffix(path.suffix + ".writing")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    temp.replace(path)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def hardware():
    report = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    for package in ("numpy", "scipy", "onnxruntime", "mlx", "mlx-metal"):
        try:
            report[package] = version(package)
        except PackageNotFoundError:
            report[package] = None
    if platform.system() == "Darwin":
        report.update(
            sw_vers=command_output("sw_vers"),
            cpu=command_output("sysctl", "machdep.cpu.brand_string", "hw.ncpu", "hw.memsize"),
            power=command_output("pmset", "-g", "batt"),
        )
    return report


def sha256_hex(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def signed_dat(path):
    path = path.resolve()
    size = path.stat().st_size
    if not size or size % 8:
        raise ValueError("DAT must contain complete float32 I/Q pairs")
    capture = read_capture(path, N310_RATE, FRAME_SAMPLES[N310_RATE])
    with path.open("rb") as stream:
        digest = sha256_hex(stream)
    verified = False
    if capture is not None:
        if "sha256" in capture:
            if capture["sha256"] != digest:
                raise ValueError(f"DAT metadata digest does not match {path.name}")
            verified = True
        else:
            # Station captures have segment ticks but no digest. Never accept a
            # signed CFR-DMN sidecar whose digest was removed or mismatched.
            ticks = capture.get("segment_ticks")
            samples = capture.get("segment_samples")
            if ("source" in capture or capture.get("mode") != "record"
                    or capture.get("capture_file") != path.name
                    or not isinstance(capture.get("rx_contiguous"), bool)
                    or not isinstance(ticks, list)
                    or not isinstance(samples, int) or samples <= 0
                    or len(ticks) * samples != size // 8):
                raise ValueError(f"unsigned DAT metadata does not match {path.name}")
    return {"file": path.name, "sha256": digest, "bytes": size,
            "capture": capture, "capture_digest_verified": verified}


def compare(expected, predictions):
    rows = []
    for reference, pred in zip(expected, predictions, strict=True):
        observed = asdict(pred)
        observed["decision"] = pred.decision
        rows.append({"expected": reference, "observed": observed,
                     "score_abs_diff": abs(pred.score - reference["score"]),
                     "nearest_flip": pred.candidate_id != reference["nearest"],
                     "accept_flip": pred.is_known != reference["is_known"],
                     "decision_flip": pred.decision != reference["decision"]})
    if not rows:
        raise ValueError("no reference frames")
    diff = [row["score_abs_diff"] for row in rows]
    summary = {"compared_frames": len(rows), "max_score_abs_diff": max(diff),
               "mean_score_abs_diff": float(np.mean(diff)), "max_score_abs_diff_row": int(np.argmax(diff))}
    summary.update({key + "s": sum(row[key] for row in rows)
                    for key in ("nearest_flip", "accept_flip", "decision_flip")})
    summary["decisions_match"] = not any(summary[key] for key in ("nearest_flips", "accept_flips", "decision_flips"))
    return rows, summary


def references(bundle):
    expected_path = bundle / "reference/expected.json"
    report = json.loads(expected_path.read_text(encoding="utf-8"))
    if report["sample_rate_hz"] != OFFICIAL_RATE or report["threshold"] != THRESHOLD:
        raise ValueError("reference rate or threshold does not match the frozen 80 MS/s profile")
    records = report["frames"]
    if not records:
        raise ValueError("no IQ reference files")
    frames = []
    for row in records:
        path = (expected_path.parent / row["path"]).resolve()
        if not path.is_relative_to(expected_path.parent.resolve()) or path.suffix != ".npy":
            raise ValueError("reference I/Q must be a .npy file inside reference/")
        if not path.is_file():
            raise FileNotFoundError(f"缺少外部参考片段 reference/{row['path']}，请检查 --bundle 目录。")
        with path.open("rb") as stream:
            if sha256_hex(stream) != row["sha256"]:
                raise ValueError(f"参考片段校验失败 reference/{row['path']}")
            stream.seek(0)
            frames.append(np.load(stream, allow_pickle=False))
    return records, frames


def make_detector(bundle, combo, rate, *, profile_path=None, mlx_readout="optimized", mlx_packed_output=True,
                  coreml_format=None, coreml_compute_units=None):
    front, backend = combo.split(":")
    return CFRDMNDetector(bundle, sample_rate_hz=rate, frontend=front, backend=backend,
                          profile_path=profile_path, mlx_readout=mlx_readout, mlx_packed_output=mlx_packed_output,
                          coreml_format=coreml_format, coreml_compute_units=coreml_compute_units)


def dat_expectations(bundle, frames, max_count):
    reference = make_detector(bundle, "scipy:cpu", N310_RATE)
    for index, iq in enumerate(dat_frames(frames, FRAME_SAMPLES[N310_RATE], max_count)):
        pred = reference.predict_iq(iq)
        yield {"dat_frame": index, "start_sample": index * FRAME_SAMPLES[N310_RATE],
               "score": pred.score, "nearest": pred.candidate_id, "is_known": pred.is_known,
               "decision": pred.decision, "identity_margin": pred.identity_margin,
               "individual_margin": pred.individual_margin}


def pair_n310(out, expected, paired):
    baseline_key, tested_key = "vdsp:coreml", "mlx:mlx"
    if baseline_key not in paired or tested_key not in paired:
        return None
    baseline = [dict(row, score=p.score, nearest=p.candidate_id, is_known=p.is_known, decision=p.decision)
                for row, p in zip(expected, paired[baseline_key], strict=True)]
    rows, stats = compare(baseline, paired[tested_key])
    write_rows(out / "n310_native_pair_check.jsonl", rows)
    return dict(stats, baseline=baseline_key, tested=tested_key)


def synthetic_60():
    rng = np.random.default_rng(310)
    frames = []
    for _ in range(4):
        noise = rng.standard_normal((FRAME_SAMPLES[N310_RATE], 2), dtype=np.float32)
        noise *= np.float32(0.025)
        frames.append(noise.view(np.complex64).reshape(-1))
    return frames


def run_case(args, path, detector, frames, pacer):
    # Warm both the main-thread and threaded execution paths before recording a phase.
    serial(detector, frames, args.warmup)
    overlap(detector, frames, mode="saturated", count=args.warmup)
    layout = args.timed_layout
    if layout == "auto":
        layout = "single" if detector.frontend_name == detector.backend_name == "mlx" else "overlap"
    phases = {}
    for name, run in (
        ("serial", lambda: serial(detector, frames, args.serial_frames)),
        ("saturated", lambda: overlap(detector, frames, mode="saturated", count=args.saturated_frames)[0]),
        ("timed_20fps", lambda: overlap(detector, frames, mode="timed", count=args.timed_frames,
                                        timed_layout=layout, pacer=pacer)[0]),
    ):
        rows = run()
        phases[name] = timing_summary(rows)
        if name == "timed_20fps":
            phases[name].update(timed_layout=layout, pacing_clock=pacer.name, pacer_fallback_reason=pacer.fallback_reason)
        write_rows(path / (name + ".jsonl"), rows)
        save(path / "timing.json", phases)
    if args.thermal_seconds:
        with ThermalSamples() as telemetry:
            thermal, origin = overlap(detector, frames, mode="saturated", seconds=args.thermal_seconds,
                                      abort=telemetry.abort)
            end = perf_counter_ns()
        write_rows(path / "thermal_frames.jsonl", thermal)
        write_rows(path / "thermal_pressure.jsonl", telemetry.samples)
        phases["thermal"] = {
            "requested_load_s": args.thermal_seconds, "pipeline_wall_s_including_drain": (end - origin) / 1e9,
            "stopped_on_critical_pressure": telemetry.abort.is_set(), "telemetry_error": telemetry.error,
            "thermal_states": sorted({sample["thermal_state"] for sample in telemetry.samples}),
            "summary": timing_summary(thermal), "wall_windows": sustained_windows(thermal, origin, end),
        }
        save(path / "timing.json", phases)
    if args.diagnostic_frames:
        rows = [dict(detector.profile_iq(frames[i % len(frames)]), index=i, source_index=i % len(frames))
                for i in range(args.diagnostic_frames)]
        write_rows(path / "diagnostic_stages.jsonl", rows)
        phases["synchronized_diagnostics"] = {
            "frames": len(rows),
            "frontend_ms": quantiles_ns([row["field_ready_ns"] - row["start_ns"] for row in rows]),
            "encoder_and_host_output_ms": quantiles_ns([row["encoded_ns"] - row["field_ready_ns"] for row in rows]),
            "readout_and_decision_ms": quantiles_ns([row["done_ns"] - row["encoded_ns"] for row in rows]),
        }
        save(path / "timing.json", phases)
    return phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, help=BUNDLE_HELP)
    parser.add_argument("--out", type=Path, required=True, help="new directory for logs")
    parser.add_argument("--combination", choices=COMBINATIONS, action="append")
    parser.add_argument("--dat", type=Path, help="one little-endian 60 MS/s DAT for paired checks and replay")
    parser.add_argument("--rates", type=int, choices=(60, 80), nargs="+")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--no-coreml-profile", action="store_true")
    parser.add_argument("--coreml-format", choices=("NeuralNetwork", "MLProgram"))
    parser.add_argument("--coreml-compute-units", choices=("CPUOnly", "ALL", "CPUAndGPU", "CPUAndNeuralEngine"))
    parser.add_argument("--mlx-readout", choices=("optimized", "frozen"), default="optimized")
    parser.add_argument("--mlx-unpacked-output", action="store_true", help="use the separate frozen output buffers")
    parser.add_argument("--timed-layout", choices=("auto", "single", "overlap"), default="auto")
    parser.add_argument("--pacer", choices=PACING_CHOICES, default="auto",
                        help="auto prefers critical kqueue on Apple Silicon; native is the prior platform clock")
    parser.add_argument("--diagnostic-frames", type=int, default=0)
    parser.add_argument("--require-realtime", action="store_true", help="fail if 60 MS/s timed P99 is >= 50 ms or any offered frame is dropped")
    parser.add_argument("--dat-check-max", type=int, help="optional maximum paired DAT frames to check")
    parser.add_argument("--replay-max-distinct", type=int, default=16, help="preload up to this many DAT frames")
    parser.add_argument("--serial-frames", type=int, default=128)
    parser.add_argument("--saturated-frames", type=int, default=256)
    parser.add_argument("--timed-frames", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--thermal-seconds", type=int, default=90)
    parser.add_argument("--rest-seconds", type=int, default=30, help="idle between full backend/rate runs")
    args = parser.parse_args()
    if min(args.serial_frames, args.saturated_frames, args.timed_frames, args.warmup,
           args.replay_max_distinct, args.dat_check_max or 1) < 1 or args.dat_check_max == 0:
        parser.error("frame counts must be positive")
    if args.rest_seconds < 0 or not 0 <= args.thermal_seconds <= 120:
        parser.error("rest must be nonnegative and thermal duration must be between 0 and 120 seconds")
    if args.rates is None:
        args.rates = ([60] if args.dat else [80]) if args.check_only else [80, 60]
    if args.dat and args.out.resolve() == args.dat.resolve().with_suffix(args.dat.suffix + ".json"):
        parser.error("reserved DAT metadata path")
    if args.dat and 60 not in args.rates:
        parser.error("--dat requires the 60 MS/s profile")
    if args.check_only and 60 in args.rates and not args.dat:
        parser.error("60 MS/s agreement requires --dat")
    if args.diagnostic_frames < 0:
        parser.error("diagnostic frames must be nonnegative")
    if args.require_realtime and (args.check_only or 60 not in args.rates):
        parser.error("--require-realtime needs a timed 60 MS/s run")

    args.combination = list(dict.fromkeys(args.combination or ("mlx:mlx", "vdsp:coreml")))
    backends = {combo.split(":")[1] for combo in args.combination}
    if args.dat:
        backends.add("cpu")  # SciPy + ONNX CPU is the same-DAT reference.
    try:
        args.bundle = require_bundle(args.bundle, backends, reference=80 in args.rates)
        if args.dat and not args.dat.is_file():
            parser.error(f"未找到 60 MS/s DAT 文件 {args.dat.name}")
        args.out.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(str(error))
    try:
        pacer_context = nullcontext() if args.check_only else DeadlinePacer(args.pacer)
    except Exception as error:
        save(args.out / "summary.json", {"passed": False, "pacer_requested": args.pacer, "error": str(error)})
        raise
    with pacer_context as pacer:
        try:
            return run_benchmark(args, pacer)
        except (OSError, ValueError) as error:
            save(args.out / "summary.json", {"passed": False, "error": str(error)})
            parser.error(str(error))


def run_benchmark(args, pacer):
    combos = args.combination
    rates = list(dict.fromkeys(rate * 1_000_000 for rate in args.rates))
    run = {"created_utc": datetime.now(timezone.utc).isoformat(), "host": hardware(),
           "clock_anchor": {"monotonic_ns": perf_counter_ns(), "utc_unix_ns": time_ns()},
           "options": {key: val.name if isinstance(val, Path) else val for key, val in vars(args).items()},
           "combos": combos, "serial_or_overlap_first_iq": "one full in-memory segment",
           "timed_period_ms": 50, "arrival_queue_depth": 2, "prepared_field_queue_depth": 2,
           "percentile_interpolation": "linear", "batch_size": 1, "cases": [],
           "effective_pacer": pacer.name if pacer is not None else None,
           "pacer_fallback_reason": pacer.fallback_reason if pacer is not None else None}
    save(args.out / "summary.json", run)
    detector_options = {"mlx_readout": args.mlx_readout, "mlx_packed_output": not args.mlx_unpacked_output,
                        "coreml_format": args.coreml_format,
                        "coreml_compute_units": args.coreml_compute_units}
    if OFFICIAL_RATE in rates:
        expected, official_frames = references(args.bundle)
        run["official_replay_source_files"] = len({frame["source_filename"] for frame in expected})
        run["official_replay_acquisition_groups"] = len({frame["acquisition_group_id"] for frame in expected})
    n310_dat = n310_expected = None
    if N310_RATE in rates and args.dat:
        n310_dat = open_dat(args.dat)
        run["dat"] = signed_dat(args.dat)
        n310_expected = list(dat_expectations(args.bundle, n310_dat, args.dat_check_max))
        if not n310_expected:
            raise ValueError("DAT contains no complete 50 ms segment")
        write_rows(args.out / "n310_scipy_cpu_reference.jsonl", n310_expected)
    failures, paired_dat_predictions = False, {}
    for rate in rates:
        if rate == OFFICIAL_RATE:
            source, frames = "DroneRFb official 80 MS/s reference subset", official_frames
        elif n310_dat is not None:
            source = "60 MS/s same-DAT replay"
            frames = [np.array(iq, copy=True) for iq in dat_frames(n310_dat, FRAME_SAMPLES[rate], args.replay_max_distinct)]
        else:
            source, frames = "synthetic 60 MS/s workload", synthetic_60()
        for combo in combos:
            path = args.out / f"{rate}_{combo.replace(':', '_')}"
            path.mkdir()
            result = {"sample_rate_hz": rate, "segment_samples": FRAME_SAMPLES[rate],
                      "duration_ms": 50, "combination": combo, "source": source, "distinct_replay_frames": len(frames)}
            run["cases"].append(result)
            print(f"{rate} samples/s {combo} ({source})", flush=True)
            try:
                detector = make_detector(args.bundle, combo, rate, **detector_options)
                result["readout"] = detector.readout_name
                if detector.backend_name == "mlx":
                    result["encoder_host_outputs"] = "separate" if args.mlx_unpacked_output else "packed"
                providers = getattr(detector.encoder, "providers", None)
                if providers is not None:
                    result["ort_session_providers"] = providers
                    result["ort_requested_provider_options"] = detector.encoder.provider_options
                if rate == OFFICIAL_RATE:
                    rows, result["reference_check"] = compare(expected, (detector.predict_iq(iq) for iq in frames))
                    write_rows(path / "official_reference_check.jsonl", rows)
                elif n310_dat is not None:
                    predictions = [detector.predict_iq(iq) for iq in dat_frames(n310_dat, FRAME_SAMPLES[rate], len(n310_expected))]
                    paired_dat_predictions[combo] = predictions
                    rows, result["reference_check"] = compare(n310_expected, predictions)
                    write_rows(path / "n310_same_dat_check.jsonl", rows)
                if "reference_check" in result:
                    failures |= not result["reference_check"]["decisions_match"]
                if not args.check_only:
                    result["timing"] = run_case(args, path, detector, frames, pacer)
                    if rate == N310_RATE:
                        result["realtime_target_passed"] = result["timing"]["timed_20fps"]["passes_50ms_p99_and_zero_drops"]
                        result["realtime_input_scope"] = "DAT replay" if n310_dat is not None else "synthetic workload"
                        if args.require_realtime:
                            failures |= not result["realtime_target_passed"]
                    thermal = result["timing"].get("thermal", {})
                    failures |= thermal.get("stopped_on_critical_pressure", False)
                    if platform.system() == "Darwin" and args.thermal_seconds:
                        failures |= bool(thermal.get("telemetry_error"))
                if combo.endswith(":coreml") and not args.no_coreml_profile:
                    detector = None
                    profiled = make_detector(args.bundle, combo, rate, profile_path=path / "ort_coreml", **detector_options)
                    try:
                        profiled.predict_iq(frames[0])
                    finally:
                        result["ort_profile"] = profiled.encoder.finish_profile()
                        profiled = None
                result["status"] = "completed"
            except Exception as error:
                result.update(status="failed", error=str(error))
                (path / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                failures = True
            finally:
                # Drop the detector only after all workers have joined, before opening the next backend.
                detector = None
                save(path / "case.json", result)
                save(args.out / "summary.json", run)
            if not args.check_only and args.rest_seconds and (rate, combo) != (rates[-1], combos[-1]):
                sleep(args.rest_seconds)
    pair = pair_n310(args.out, n310_expected, paired_dat_predictions)
    if pair is not None:
        run["n310_native_pair"] = pair
        failures |= not pair["decisions_match"]
    run["passed"] = not failures
    if platform.system() == "Darwin":
        run["power_at_end"] = command_output("pmset", "-g", "batt")
    save(args.out / "summary.json", run)
    print(args.out / "summary.json")
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
