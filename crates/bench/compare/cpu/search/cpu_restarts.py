"""Compare affine Rust builds in balanced groups of fresh Linux processes.

Every group has new workers. A group contributes a single paired latency ratio per test, even for an expensive case with many calls in each block.
"""

import json
import math
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from _affine_cpu import parser, prepare


def installations(control, trials):
    paths = {"baseline": control}
    for trial in trials:
        name, sep, path = trial.partition("=")
        if (
            not sep
            or not path
            or not re.fullmatch(r"[a-z][a-z0-9_-]*", name)
            or name in paths
        ):
            raise ValueError("use a unique lower-case NAME=DIR for each candidate")
        paths[name] = Path(path).resolve()
    if len(paths) < 2 or len(set(paths.values())) != len(paths):
        raise ValueError("use separate installation directories")
    if not all(
        (p / "arbolearn_native" / "__init__.py").is_file() for p in paths.values()
    ):
        raise ValueError("each directory must contain the arbolearn_native package")
    return paths


def schedule(names, index):
    from _timing import balanced

    launch = balanced(names, index + 1)
    # Odd sizes need reversed rows. Use two cycles for a pair of builds.
    period = len(names) * (1 + len(names) % 2)
    return launch, [balanced(launch, i + 1) for i in range(max(4, period))]


def measure(case, paths, launch, order, args):
    from _isolated import fields, worker
    from _regression.identity import check_workloads
    from _regression.paired import valid_block
    from regression import check_outputs, same_output

    timing = {name: [] for name in launch}
    with ExitStack() as stack:
        calls = {
            name: stack.enter_context(
                worker("rust", case, None, args.seed, 5, paths[name])
            )
            for name in launch
        }
        # Allow identical builds in separate files for A/A controls.
        seen = []
        for call in calls.values():
            if any(call.extension.samefile(other) for other in seen):
                raise ValueError("two workers imported the same extension file")
            seen.append(call.extension)
        for row in order:
            for name in row:
                block = calls[name](args.repeat)
                if not valid_block(block, args.repeat):
                    raise ValueError(f"invalid timing block for {name}")
                timing[name].append(block)
        results = {name: call(0) for name, call in calls.items()}

    # The parent runs NumPy transitions with the original Rust tree driver.
    info = {}
    oracle = fields(case.build("numpy", None, args.seed, metadata=info)())
    check_workloads(case.operation, info, *(w for w, _ in results.values()))
    workers = {}
    reference = results["baseline"][1]
    for name, (meta, arrays) in results.items():
        errors = check_outputs(case, arrays, oracle)
        same = {
            key: same_output(x, y)
            for key, x, y in zip(errors, arrays, reference, strict=True)
        }
        if not all(same.values()):
            raise ValueError(f"output bytes changed in {name} for {case.operation}")
        workers[name] = meta | {
            "blocks_ns": timing[name],
            "max_error": errors,
            "identical": same,
        }
    return {"case": case.metadata(), "per_call": case.units[1], "workers": workers}


def compare(groups):
    """Aggregate within each fresh group before testing across groups.

    Each group maps case names to named builds, then metrics to one positive quantile per timing block. Keep ties against both directions.
    """
    from _regression.paired import apply_holm, sign_probability

    if not groups or not groups[0]:
        raise ValueError("missing restart groups or cases")

    def valid(values):
        return all(type(x) in (int, float) and 0 < x < math.inf for x in values)

    tests = {}
    names = set(next(iter(groups[0].values())))
    size = None
    if "baseline" not in names or len(names) < 2:
        raise ValueError("missing control or candidate")
    for group in groups:
        if group.keys() != groups[0].keys():
            raise ValueError("case set changed between groups")
        for case, builds in group.items():
            if builds.keys() != names:
                raise ValueError("build set changed between cases")
            for name in sorted(names - {"baseline"}):
                pair = tests.setdefault((case, name), {"paired": {}})["paired"]
                for metric in ("median", "p95"):
                    left = builds[name][metric]
                    right = builds["baseline"][metric]
                    if size is None:
                        size = len(right)
                    if (
                        not size
                        or len(left) != size
                        or len(right) != size
                        or not valid(left)
                        or not valid(right)
                    ):
                        raise ValueError("invalid block quantiles")
                    item = pair.setdefault(metric, {"ratios": []})
                    item["ratios"].append(
                        median(a / b for a, b in zip(left, right, strict=True))
                    )
    for test in tests.values():
        for row in test["paired"].values():
            values = row["ratios"]
            faster = sum(x < 1 for x in values)
            slower = sum(x > 1 for x in values)
            tail = sign_probability(max(faster, slower), len(values))
            row.update(median_ratio=median(values), faster=faster, p=min(1, 2 * tail))
    apply_holm(tests)
    # A two-sided rejection can also mean an improvement.
    for test in tests.values():
        for row in test["paired"].values():
            del row["regression"]
    return {key: test["paired"] for key, test in tests.items()}


def quantiles(blocks):
    from _timing import p95

    return {
        "median": [median(b) for b in blocks],
        "p95": [p95(b) for b in blocks],
    }


def main():
    cli = parser(__doc__)
    cli.add_argument("--trial", action="append", required=True, metavar="NAME=DIR")
    cli.add_argument("--case", nargs="+", required=True)
    cli.add_argument("--groups", type=int, default=12)
    cli.add_argument("--repeat", type=int, default=21)
    args = cli.parse_args()
    affinity, cases = prepare(cli, args, args.case)
    try:
        paths = installations(args.control, args.trial)
    except ValueError as err:
        cli.error(str(err))
    if args.seed < 0 or args.groups < 1 or args.repeat < 1:
        cli.error("use a nonnegative seed and positive groups and repeat")
    if args.output.exists():
        cli.error("choose a new output file")
    sys.path.insert(0, str(args.control))
    report = {"affinity": affinity, "seed": args.seed, "restarts": []}
    records = []
    signatures = {}
    workload_ids = {}
    for i in range(args.groups):
        launch, order = schedule(list(paths), i)
        start = i % len(args.case)
        entries = {
            case: measure(cases[case], paths, launch, order, args)
            for case in args.case[start:] + args.case[:start]
        }
        for case, entry in entries.items():
            for name, w in entry["workers"].items():
                identity = (w["extension_sha256"], w["numpy"])
                digest = w["workload_sha256"]
                if (
                    signatures.setdefault(name, identity) != identity
                    or workload_ids.setdefault(case, digest) != digest
                ):
                    raise ValueError(f"worker identity changed in {case} for {name}")
        records.append(
            {
                case: {
                    name: quantiles(w["blocks_ns"])
                    for name, w in entry["workers"].items()
                }
                for case, entry in entries.items()
            }
        )
        report["restarts"].append(
            {"launch": launch, "order": order, "results": entries}
        )
        print(f"completed group {i + 1}/{args.groups}", flush=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, allow_nan=False)
        out.write("\n")
    for (case, name), metrics in compare(records).items():
        for metric, row in metrics.items():
            print(
                case, name, metric, f"{row['median_ratio']:.4f}", "Holm", row["holm_p"]
            )


if __name__ == "__main__":
    main()
