"""Compare separate and combined gradient checks on the same supervised traces."""

import argparse
import gzip
import json
import lzma
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from columns import verify
from review import SHAPES, kernel_count, ns, require, sha, table

PAIRS = tuple((case, "columns8") for case in SHAPES)
ARMS = ("reference", "optimized")


def checked(data, arm, worker):
    verify.check(data, pairs=PAIRS)
    head, *reports = map(json.loads, data.splitlines())
    workers = head["workers"]
    require(
        workers["supervised"] == worker[arm]
        and all(
            workers[k] == worker[k] for k in ("capture.py", "_fixture.py", "panel.py")
        ),
        "different timing or tracing worker",
    )
    return (head["nsys"], workers | {"supervised": ""}), reports


def duration(activity, prefix):
    total = sum(
        ns(v)
        for name, v in activity["kernel_breakdown"].items()
        if name.startswith(prefix)
    )
    return f"{total / 1000:.3f}"


def configuration(report):
    modes = {m: report["captures"][m]["metadata"].copy() for m in verify.MODES}
    # The time to initialize each JAX process is an observation, not a setting.
    setup = modes["jax"].pop("setup_ns")
    require(type(setup) is int and setup > 0, "invalid setup time")
    return modes


def compare(before, after):
    rows = []
    for case, a, b in zip(SHAPES, before, after, strict=True):
        require(
            all(a[key] == b[key] for key in ("spec", "fixture", "checks"))
            and configuration(a) == configuration(b),
            "different inputs, builds or numerical results",
        )
        graphs = []
        for arm, report in zip(ARMS, (a, b), strict=True):
            activity = report["captures"]["sequence"]["activity"]
            count = activity["graph_nodes"]["kernel"]["calls"]
            steps = kernel_count(activity, "step_kernel_group_")
            guards = kernel_count(activity, "guard_")
            require(
                steps == 32 and guards == (32 if arm == "reference" else 0),
                "unexpected guard or Adam kernel count",
            )
            graphs.append(count)

            rows.append(
                (
                    case,
                    arm,
                    count,
                    guards,
                    steps,
                    duration(activity, "guard_"),
                    duration(activity, "step_kernel_group_"),
                    f"{ns(activity['kernels']) / 1000:.3f}",
                )
            )
        require(graphs[0] - graphs[1] == 32, "unexpected change in graph work")
    return "\n".join(
        table(
            "Case,Build,Graph Kernels,Checks,Adam,Check Time,Adam Time,All Kernel Time",
            rows,
        )
    )


def audit(data):
    archive = HERE.parents[1] / "controls/guard/runs.jsonl.xz"
    with lzma.open(archive, "rb") as file:
        workers = json.loads(next(file))["workers"]
    (left, before), (right, after) = (
        checked(data[arm], arm, workers[arm]) for arm in ARMS
    )
    require(left == right, "different profiler or Python controls")
    return compare(before, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, help="raw trace directories")
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--readme", action="store_true")
    args = parser.parse_args()
    if args.create and not args.root:
        parser.error("--create requires original traces")
    data = {}
    for arm in ARMS:
        path = HERE / f"{arm}.jsonl.gz"
        if args.root:
            data[arm] = verify.source(args.root / arm, pairs=PAIRS)
            if path.exists():
                require(
                    data[arm] == gzip.decompress(path.read_bytes()), "different trace"
                )
        else:
            data[arm] = gzip.decompress(path.read_bytes())
    rendered = audit(data)
    if args.readme:
        text = (HERE / "README.md").read_text()
        require(
            rendered in text and all(sha(d) in text for d in data.values()),
            "stale report",
        )
    for arm, raw in data.items():
        path = HERE / f"{arm}.jsonl.gz"
        if args.create and not path.exists():
            with path.open("xb") as file:
                file.write(gzip.compress(raw, mtime=0))
        print(arm, sha(raw))
    print(rendered)


if __name__ == "__main__":
    main()
