"""Check Tree Backup and Retrace against RLax or a parallel JAX scan."""

import argparse
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from _timing import Comparisons, balanced, p95
from _traces import oracle


def scan_pairs(shapes):
    """Both methods at every shape, matching preparation and return costs."""
    return {("native " + k, "jax " + k): 2 * shapes for k in ("fresh", "prepared")}


def record_scans(summary, samples):
    times = {k: statistics.median(v) for k, v in samples.items()}
    times.update({"p95_" + k: p95(v) for k, v in samples.items()})
    for left, right in scan_pairs(1):
        summary.record(times, left, right)


def _matrix(rows, height, width, name):
    # Reject a flattened array with the right element count and mixed Booleans
    # before NumPy can convert them to plausible floating-point measurements.
    if (
        not isinstance(rows, list)
        or len(rows) != height
        or any(
            not isinstance(row, list)
            or len(row) != width
            or any(type(x) not in (int, float) for x in row)
            for row in rows
        )
    ):
        raise ValueError(f"expected numeric {name} with shape ({height}, {width})")
    values = np.asarray(rows)
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"invalid {name}")
    return values.astype(np.float64, copy=False)


def _inputs(rows, batch, steps, continuous):
    """Verify the requested fixture independently of the supplied targets."""
    data = _matrix(rows, batch * steps, 6, "inputs")
    i = np.arange(len(data), dtype=np.int64)

    def check(column, name, expected):
        # All six columns in examples/off_policy.rs are exact binary fractions.
        if not np.all(data[:, column] == expected):
            mode = "continuous" if continuous else "segmented"
            raise ValueError(
                f"unexpected {name} in the {mode} fixture, check the off_policy executable"
            )

    check(0, "reward", (i * 17 % 127 - 63) / 32)
    check(1, "discount", 1 if continuous else np.where(i % 101 == 0, 0, 1 - i % 5 / 64))
    check(2, "value", (i * 23 % 127 - 63) / 32)
    check(3, "Q", (i * 31 % 127 - 63) / 32)
    check(4, "target", 1 if continuous else i * 13 % 33 / 32)
    check(5, "behavior", (i * 7 % 32 + 1) / 32)
    reward, discount, value, q, target, behavior = data.reshape(
        batch, steps, 6
    ).transpose(2, 0, 1)
    # The reward belongs to this row. The correction uses the following action.
    v = np.concatenate([value[:, 1:], np.full((batch, 1), 0.75)], axis=1)
    return reward, discount, v, q[:, 1:], target[:, 1:], behavior[:, 1:]


def _timings(sample, repeat, gpu):
    samples = {}
    for key in (
        "ms",
        "packed",
        "prepare_cpu",
        "gpu",
        "prepare_gpu",
        "direct",
        "columns",
    ):
        if key not in sample:
            raise ValueError(f"missing {key} timings, check the off_policy executable")
        times = sample[key]
        if not gpu and key in ("gpu", "prepare_gpu"):
            if times is not None:
                raise ValueError("inconsistent CUDA timing paths")
            continue
        # The scalar reference warms up while computing the targets. All
        # other Rust paths report one extra first call before the warm series.
        skip = int(key != "ms")
        if (
            not isinstance(times, list)
            or len(times) != repeat + skip
            or not all(type(x) in (int, float) and 0 < x < math.inf for x in times)
        ):
            raise ValueError(f"invalid {key} timings, check the off_policy executable")
        samples["Rust" if key == "ms" else key] = times[skip:]
    return samples


def checked_fixture(result, batch, steps, repeat, continuous):
    """Validate both algorithms before timing either one against another engine."""
    if not isinstance(result, dict) or not all(
        isinstance(result.get(key), dict) for key in ("tree", "retrace")
    ):
        raise ValueError(
            "missing Tree Backup or Retrace, check the off_policy executable"
        )
    arrays = _inputs(result.get("inputs"), batch, steps, continuous)
    gpu = result["tree"].get("gpu") is not None
    methods = {}
    for key in ("tree", "retrace"):
        sample = result[key]
        expected = _matrix(sample.get("targets"), batch, steps, f"{key} targets")
        samples = _timings(sample, repeat, gpu)
        independent = oracle.action_returns(
            *(x.T for x in arrays[:5]), arrays[5].T if key == "retrace" else None
        )
        np.testing.assert_allclose(
            independent, expected.T, atol=1e-12, rtol=0, equal_nan=False, err_msg=key
        )
        err = float(np.max(np.abs(independent - expected.T)))
        methods[key] = expected, err, samples
    return arrays, methods


def measure_native(arrays, retrace, expected, ref, device, repeat, *, paired=False):
    from arbolearn_native import TraceBatch, off_policy_returns

    r, d, v, q, pi, mu = (np.ascontiguousarray(x.T) for x in arrays)

    def prepare():
        return TraceBatch(r, d, v, q, pi, behavior=mu if retrace else None, cuda=device)

    def scan(batch):
        return batch.run(gamma=0.97, trace_decay=0.85, arrays=True)

    native = prepare()
    calls = [
        ("native prepared", lambda: scan(native)),
        ("native fresh", lambda: scan(prepare())),
    ]
    if paired:
        calls.extend(ref.action_scans((r, d, v, q, pi, mu), retrace))
    elif ref is not None:
        calls.append(ref.off_policy_host(arrays, retrace))
    if device is None:

        def once():
            return off_policy_returns(
                r,
                d,
                v,
                q,
                pi,
                behavior=mu if retrace else None,
                gamma=0.97,
                trace_decay=0.85,
                arrays=True,
            )

        calls.append(("native direct", once))
    durations = {name: [] for name, _ in calls}
    for iteration in range(repeat + 1):
        for name, call in balanced(calls, iteration):
            start = time.perf_counter()
            actual = call()
            durations[name].append((time.perf_counter() - start) * 1000)
            if actual.shape != expected.shape or actual.dtype != np.float64:
                raise ValueError(f"unexpected {name} result shape or precision")
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, equal_nan=False
            )
            del actual
    return {name: times[1:] for name, times in durations.items()}


def compare(args, batch, steps, ref, device, summary):
    command = [args.executable.resolve(), str(batch), str(steps)]
    if args.continuous:
        command.append("--continuous")
    if args.repeat != 11:
        command += ["--repeat", str(args.repeat)]
    arrays, methods = checked_fixture(
        json.loads(subprocess.check_output(command)),
        batch,
        steps,
        args.repeat,
        args.continuous,
    )
    for key, (expected, err, samples) in methods.items():
        if ref is not None and not args.paired_scan:
            other, first, resident = ref.off_policy(
                arrays, key == "retrace", expected, args.repeat
            )
            err = max(err, other)
            samples.update(resident)
        if args.native:
            samples.update(
                measure_native(
                    arrays,
                    key == "retrace",
                    expected.T,
                    ref,
                    device,
                    args.repeat,
                    paired=args.paired_scan,
                )
            )
        if any(len(times) != args.repeat for times in samples.values()):
            raise ValueError("mismatched sample counts, check the executable version")
        if args.paired_scan:
            record_scans(summary, samples)
        name = f"{batch} by {steps}, {key}"
        costs = []
        for label, times in samples.items():
            median = statistics.median(times)
            if label == "RLax":
                costs.append(f"RLax first/median {first:.4f}/{median:.6f} ms")
            else:
                costs.append(
                    f"{label} {median:.6f}" + (" ms" if label == "Rust" else "")
                )
        print(f"{name}, error {err:.3g}, " + ", ".join(costs), flush=True)
        if args.spread:
            tails = ", ".join(f"{k} {p95(v):.6f}" for k, v in samples.items())
            print(
                f"{name}, p95 over {args.repeat} warm calls in ms, {tails}", flush=True
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument(
        "--shape", nargs=2, action="append", type=int, metavar=("LANES", "STEPS")
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="also verify the installed arbolearn-native wheel",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="set discount and target probability to one on long windows",
    )
    parser.add_argument(
        "--native-only",
        action="store_true",
        help="use an independent NumPy recurrence without JAX or RLax",
    )
    parser.add_argument(
        "--cuda", type=int, help="wheel device for --native --native-only"
    )
    parser.add_argument(
        "--repeat", type=int, default=11, help="warm calls per measurement"
    )
    parser.add_argument(
        "--spread", action="store_true", help="also report nearest-rank warm p95"
    )
    parser.add_argument(
        "--paired-scan",
        action="store_true",
        help="rotate matched native and parallel JAX scans, no RLax required",
    )
    parser.add_argument(
        "--require-no-slower",
        action="store_true",
        help="require both median and p95 for every --paired-scan case",
    )
    args = parser.parse_args()
    if args.require_no_slower:
        args.paired_scan = args.spread = True
    if args.paired_scan:
        if args.native_only:
            parser.error("a paired scan needs JAX, incompatible with --native-only")
        args.native = True
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.shape and any(min(shape) < 1 for shape in args.shape):
        parser.error("each shape needs positive lanes and steps")
    if args.cuda is not None and args.cuda < 0:
        parser.error("expected a nonnegative CUDA index")
    if args.cuda is not None and not (args.native_only and args.native):
        parser.error("--cuda requires --native --native-only")
    with oracle.reference(args.native_only, rlax=not args.paired_scan) as ref:
        run(args, parser, ref)


def run(args, parser, ref):
    device = ref.cuda() if ref is not None else args.cuda
    shapes = [
        (1, 32),
        (1, 2048),
        (128, 128),
        (64, 2048),
        (256, 512),
        (1024, 128),
        (4096, 32),
        (16384, 8),
    ]
    if args.continuous:
        shapes = [
            (1, 2048),
            (4, 32768),
            (15, 8193),
            (32, 4096),
            (64, 2048),
            (128, 1024),
        ]
    shapes = args.shape or shapes
    summary = Comparisons()
    for batch, steps in shapes:
        compare(args, batch, steps, ref, device, summary)
    if args.continuous:
        print("No internal trace cuts", flush=True)
    if args.paired_scan:
        summary.report()
        if args.require_no_slower and (
            issues := summary.regressions(scan_pairs(len(shapes)))
        ):
            parser.error("\n".join(issues))


if __name__ == "__main__":
    main()
