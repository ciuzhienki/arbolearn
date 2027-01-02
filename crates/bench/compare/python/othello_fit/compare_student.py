"""Alternate independent Burn and JAX fits on one CUDA device.

Use a new output directory. Each arm gets a new process and reads the
same private copy of the archive. Sample memory after the final synchronized
fit, with the model still resident and before the separate one-step audit.
"""

import argparse
import hashlib
import json
import os
import random
import selectors
import subprocess
import sys
import tempfile
import time
from itertools import pairwise
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SUPPORT = [str(HERE.parent), str(HERE.parents[1] / "training")]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "cubecl"), *SUPPORT]

import check_student
import gradient_clocks as clocks
import quality_student
from _isolated import (
    accelerator,
    compare_cuda_files,
    cuda_libs,
    gpu_mib,
    process_memory,
    sm_clock,
)
from _regression.paired import apply_holm, compare_blocks, summarize

# Keep the original two-interval coverage bound independent of polling speed.
INTERVAL_NS = 15_000_000
POLL_NS = 10_000_000
MAX_GAP_NS = 30_000_000
MAX_SPREAD = 0.05
# A child must also close its pipes on a hung driver or a stalled audit.
WORKER_TIMEOUT = 1800
NAMES = {"rust": "Student", "jax": "JAX"}


def poll(clock):
    """Preserve NVML timestamps and record the sampler's own scheduling."""
    if not sys.platform.startswith("linux"):
        return clocks.sample(clock)
    from resource import RUSAGE_THREAD, getrusage
    from time import thread_time_ns

    before = getrusage(RUSAGE_THREAD)
    start = thread_time_ns()
    row = clocks.sample(clock)
    row["read_cpu_ns"] = thread_time_ns() - start
    after = getrusage(RUSAGE_THREAD)
    row["voluntary_switches"] = after.ru_nvcsw - before.ru_nvcsw
    row["involuntary_switches"] = after.ru_nivcsw - before.ru_nivcsw
    return row


def observe(process, clock):
    """Wait for the memory barrier, retaining clock reads around the timed block."""
    samples = []
    with selectors.DefaultSelector() as ready:
        ready.register(process.stdout, selectors.EVENT_READ)
        tick = time.monotonic_ns()
        end = tick + int(WORKER_TIMEOUT * 1e9)
        pending = b"fit-done\n"
        while pending:
            now = time.monotonic_ns()
            if clock and tick <= now < end:
                sample = poll(clock)
                samples.append(sample)
                # Schedule from fixed monotonic ticks. A late read covers one
                # tick only. Keep it and allow a pipe check before reading again.
                late = sample["start_monotonic_ns"][0] - tick
                tick += (1 + late // POLL_NS) * POLL_NS
                now = time.monotonic_ns()
            if now >= end:
                raise subprocess.TimeoutExpired(process.args, WORKER_TIMEOUT)
            wake = min(end, tick) if clock else end
            if ready.select(max(0, wake - now) / 1e9):
                part = os.read(process.stdout.fileno(), len(pending))
                if not part or not pending.startswith(part):
                    raise RuntimeError(
                        "student worker did not reach the memory barrier"
                    )
                pending = pending[len(part) :]
        if clock:
            samples.append(poll(clock))
    pid = process.pid
    images = {}
    memory = {
        **process_memory(pid),
        "gpu_resident_mib": gpu_mib(pid),
        "cuda": cuda_libs(pid, identities=images),
        "_images": images,
    }
    return samples, memory


def capture(command, env):
    start = time.perf_counter_ns()
    with (
        sm_clock(True) as clock,
        subprocess.Popen(
            [*command, "--observe"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        ) as process,
    ):
        try:
            samples, memory = observe(process, clock)
            output, _ = process.communicate(input=b"audit\n", timeout=WORKER_TIMEOUT)
            elapsed = time.perf_counter_ns() - start
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return output, samples, memory, elapsed


def clock_rule():
    return {
        "min_inside": 2,
        "max_gap_ns": min(2 * INTERVAL_NS, MAX_GAP_NS),
        "max_spread": MAX_SPREAD,
    }


def clock_window(samples, row):
    issues = [] if samples else ["no_samples"]
    if not clocks.consistent_clock(samples):
        issues.append("clock_discontinuity")
    result = clocks.window(samples, row, clock_rule(), issues)
    # Preserve slow and invalid reads. A missing bracket retains the entire
    # affected side. A discontinuity needs the full trace for a fresh audit.
    before, after = result["before_index"], result["after_index"]
    start = before if before is not None else 0
    stop = after + 1 if after is not None else len(samples)
    result["samples"] = samples[start:stop]
    if before is not None:
        result["before_index"] = 0
    if after is not None:
        result["after_index"] = after - start
    return result


def clock_sampling(window):
    """Explain actual polling and NVML latency separately from the coverage rule."""
    samples = window["samples"]
    starts = [s["start_monotonic_ns"][0] for s in samples]
    intervals = [b - a for a, b in pairwise(starts)]
    reads = [s["end_monotonic_ns"][1] - s["start_monotonic_ns"][0] for s in samples]
    valid = (i for i, s in enumerate(samples) if clocks.mhz(s) is not None)
    gap = window["max_gap_ns"]
    # Match gradient_clocks.window's conservative Unix gap, including both
    # reads and any missing MHz values in between.
    indices = next(
        (
            [i, j]
            for i, j in pairwise(valid)
            if samples[j]["end_unix_ns"] - samples[i]["start_unix_ns"] == gap
        ),
        None,
    )
    return {
        "median_interval_ns": median(intervals) if intervals else None,
        "max_interval_ns": max(intervals, default=None),
        "max_read_ns": max(reads, default=None),
        "max_gap_indices": indices,
    }


def read_fit(raw, digest, name):
    row = json.loads(raw, object_pairs_hook=check_student._unique)
    if "record_sha256" in row:
        raise ValueError("unexpected archive hash in raw worker output")
    row["record_sha256"] = digest
    check_student.validate(row, NAMES[name])
    return row


def paired_clock(runs):
    rates = []
    for name in NAMES:
        window = runs[name]["clocks"]
        if not window["covered"]:
            return None
        rates.extend(row["sm_mhz"] for row in window["samples"])
    return (max(rates) - min(rates)) / min(rates)


def clock_issues(runs, spread):
    issues = [
        f"{name}.{issue}" for name in NAMES for issue in runs[name]["clocks"]["issues"]
    ]
    if spread is not None and spread > MAX_SPREAD:
        issues.append("clock_drift")
    return issues


def measure(commands, path, digest, order, env, *, program, save=None):
    if len(order) != 2 or set(order) != set(NAMES):
        raise ValueError("each student must run exactly once per pair")

    def check_program():
        if check_student.binary_id(commands["rust"][0]) != program:
            raise ValueError("student program changed during the comparison")

    requested = check_student.deterministic_ops_requested(env)
    check_program()
    arms = {}
    reports = {}
    images = {}
    for name in order:
        raw, samples, memory, elapsed = capture(commands[name], env)
        check_program()
        images[name] = memory.pop("_images", {})
        row = read_fit(raw, digest, name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("student archive changed during the comparison")
        if save:
            save(name, row)
        arms[name] = row
        window = clock_window(samples, row)
        reports[name] = {
            "clocks": window,
            "clock_sampling": clock_sampling(window),
            "memory": memory,
            "process_ns": elapsed,
            "f32_sha256": {
                k: check_student.f32_digest(row[k]) for k in ("losses", "final")
            },
            **{k: v for k, v in row.items() if k not in ("first", "final")},
        }
    compare = check_student.compare(arms["rust"], arms["jax"])
    quality = quality_student.evaluate(
        json.loads(path.read_bytes()), {k: arms[k] for k in NAMES}
    )
    spread = paired_clock(reports)
    return {
        "program_sha256": program,
        "deterministic_ops_requested": requested,
        "order": order,
        "arms": reports,
        "clock_spread": spread,
        "clock_issues": clock_issues(reports, spread),
        "cuda_files": compare_cuda_files(images["rust"], images["jax"]),
        "accuracy": compare,
        "quality": quality,
    }


def _quality(rows):
    """Worst observed held-out outcomes. Equal-score switches can be harmless."""
    if not any(rows):
        return None
    if not all(rows):
        raise ValueError("incomplete student quality evidence")
    (holdout,) = {row["holdout"] for row in rows}
    choices = [row["pairs"][0] for row in rows]
    result = {
        "holdout": holdout,
        "max_disagreements": max(c["disagreements"] for c in choices),
        "max_unequal_score_disagreements": max(
            c["disagreements"] - c["equal_score_disagreements"] for c in choices
        ),
    }
    for name in NAMES:
        grades = [r["arms"][name] for r in rows]
        result[name] = {
            "min_optimal": min(g["optimal"] for g in grades),
            "max_mean_regret": max(g["mean_regret"] for g in grades),
            "max_value_mae": max(g["value_mae"] for g in grades),
        }
    return result


def _evidence(pairs):
    """Each worker exports its last timed fit. No bitwise test across trainers."""
    program = pairs[0].get("program_sha256")
    requested = pairs[0].get("deterministic_ops_requested")
    if (
        not check_student._sha256(program)
        or type(requested) is not bool
        or any(
            pair.get("program_sha256") != program
            or pair.get("deterministic_ops_requested") is not requested
            for pair in pairs
        )
    ):
        raise ValueError("inconsistent student program or determinism settings")
    repeatability = {}
    for name in NAMES:
        arms = [p["arms"][name] for p in pairs]
        for arm in arms:
            check_student.verify_digests(arm)
        counts = {
            key: len({arm["f32_sha256"][key] for arm in arms})
            for key in ("losses", "final")
        }
        repeatability[name] = {
            "workers": len(arms),
            "distinct_f32_sha256": counts,
            "last_fit_bitwise_equal": (
                max(counts.values()) == 1 if len(arms) > 1 else None
            ),
            "max_repeat_loss_spread": max(a["repeat_loss_max_spread"] for a in arms),
        }
    return {
        "program_sha256": program,
        "deterministic_ops_requested": requested,
        "repeatability": repeatability,
        "accuracy": {
            phase: {
                k: max(p["accuracy"][phase][k] for p in pairs)
                for k in ("max_abs", "relative_l2")
            }
            for phase in ("first", "losses", "final")
        },
        "quality": _quality([p["quality"] for p in pairs]),
    }


def summary(pairs):
    if not pairs:
        raise ValueError("no paired student fits")
    expected = None
    for pair in pairs:
        for name, trainer in NAMES.items():
            row = pair["arms"][name]
            fields = check_student.metadata(row, trainer)
            if expected is None:
                expected = fields
            if fields != expected:
                raise ValueError("inconsistent student timing blocks")
    blocks = {k: [pair["arms"][k]["times_ns"] for pair in pairs] for k in NAMES}
    steps = pairs[0]["arms"]["rust"]["steps"]
    result = {k: summarize(rows, steps) for k, rows in blocks.items()}
    result["paired"] = compare_blocks(blocks["rust"], blocks["jax"])
    apply_holm({"fit": result})
    # A failure leaves *all* blocks in the report, for diagnosis only.
    result["clock_matched"] = all(
        p["clock_spread"] is not None and p["clock_spread"] <= MAX_SPREAD for p in pairs
    )
    # Preserve the shape of archived summaries. They have no mapping
    # evidence and cannot establish a like-for-like library comparison.
    if any("cuda_files" in p for p in pairs):
        result["files_matched"] = all(
            p.get("cuda_files", {}).get("matched") is True for p in pairs
        )
    # Historical summaries are re-created byte for byte by the exporter.
    # Some of those reports already included f32 fingerprints.
    if any("program_sha256" in p or "deterministic_ops_requested" in p for p in pairs):
        result.update(_evidence(pairs))
    return result


def write(path, row):
    with path.open("x", encoding="utf-8") as out:
        json.dump(row, out, allow_nan=False, separators=(",", ":"))
        print(file=out)


def run(args, path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    env = os.environ.copy()
    paths = SUPPORT + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.update(JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    options = [
        path,
        str(args.group),
        str(args.repeats),
        "--warmup-ms",
        str(args.warmup_ms),
    ]
    binary = args.program.resolve(strict=True)
    commands = {
        "rust": [binary, "--student-training", *options],
        "jax": [sys.executable, "-B", "-m", "othello_fit.worker", *options],
    }
    order = [list(NAMES), list(reversed(NAMES))] * (args.blocks // 2)
    random.Random(args.seed).shuffle(order)
    requested = check_student.deterministic_ops_requested(env)
    program = check_student.binary_id(binary)
    write(
        args.output / "run.json",
        {
            "program_sha256": program,
            "deterministic_ops_requested": requested,
            "record_sha256": digest,
            "gpu": accelerator(0),
            "order": order,
            "clock_interval_ns": POLL_NS,
            "clock_rule": clock_rule(),
            "seed": args.seed,
        },
    )
    pairs = []
    for index, names in enumerate(order):

        def save(name, row, i=index):
            write(args.output / f"{i}-{name}.json", row)

        pair = measure(
            commands,
            path,
            digest,
            names,
            env,
            program=program,
            save=save if args.keep_weights else None,
        )
        arm = pair["arms"]["rust"]
        if (arm["group_steps"], arm["repeats"], arm["warmup_ms"]) != (
            args.group,
            args.repeats,
            args.warmup_ms,
        ):
            raise ValueError("student timing settings differ from request")
        write(args.output / f"pair-{index}.json", pair)
        print(index, names, pair["clock_spread"], flush=True)
        pairs.append(pair)
    report = summary(pairs)
    write(args.output / "summary.json", report)
    for name in NAMES:
        row = report[name]
        print(name, row["median_us"], row["p95_us"], row["per_second"])
        repeat = report["repeatability"][name]
        if repeat["last_fit_bitwise_equal"] is False:
            print(name, "last fit differs across workers. See accuracy and quality.")
        if repeat["max_repeat_loss_spread"]:
            print(name, "losses varied within a worker. See repeatability.")
    if not report["clock_matched"]:
        print("Diagnostic only. Clock mismatch or incomplete sampling.")
    if not report.get("files_matched"):
        print("Diagnostic only. Inconsistent or unavailable shared CUDA files.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--warmup-ms", type=int, default=2200)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=48271)
    parser.add_argument("--keep-weights", action="store_true")
    args = parser.parse_args(argv)
    if args.group < 1 or args.repeats < 1 or args.warmup_ms < 0:
        parser.error("expected positive group and repeats and nonnegative warmup")
    if args.blocks < 2 or args.blocks % 2:
        parser.error("use an even number of paired blocks")
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "archive.json"
        path.write_bytes(args.file.read_bytes())
        run(args, path)


if __name__ == "__main__":
    main()
