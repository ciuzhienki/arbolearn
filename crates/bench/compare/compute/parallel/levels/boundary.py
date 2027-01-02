"""Exercise the new packed arithmetic against the original level kernel."""

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import compare as c


def cases():
    u = float.fromhex("0x1p-1074")
    yield "subnormal", c.fixtures.menu([744, 0], [3 * u, 2]).graph
    yield "wide", c.wide(7, 257)
    yield "chance", next(g for name, g in c.fixtures.graphs() if name == "chance")
    # A common continuation survives the exact weighted sum of the two rewards.
    x = 2**60
    yield (
        "cancel",
        {
            "levels": [0, 1, 2],
            "states": [(0, 0, 1, 2), (1, 1, 1, 2)],
            "actions": [(1, 2), (1, 3)],
            "outcomes": [(1, 3 * x, 1, 1), (3, -x, 1, 1), (1, 0.5, 0, 1)],
        },
    )


def call(args, name, graph, backend, precision, schedule):
    stem = f"{name}-{backend}-{precision}-{schedule}"
    graph_bytes = c.generate.text(graph).encode()
    t = time.monotonic_ns()
    run = subprocess.run(
        [args.worker, backend, precision, schedule, "1"],
        input=graph_bytes,
        capture_output=True,
        check=False,
        timeout=120,
    )
    elapsed = time.monotonic_ns() - t
    if args.save:
        (args.save / f"{stem}.out").write_bytes(run.stdout)
        (args.save / f"{stem}.tsv").write_bytes(run.stderr)
        with (args.save / "calls.jsonl").open("a") as f:
            print(
                json.dumps(
                    {
                        "name": stem,
                        "input_sha256": hashlib.sha256(graph_bytes).hexdigest(),
                        "exit": run.returncode,
                        "elapsed_ns": elapsed,
                    }
                ),
                file=f,
            )
    if name == "subnormal" and precision == "f32":
        c.verify.require(
            run.returncode == 1
            and not run.stdout
            and run.stderr.strip()
            == b'Error: "numeric input is outside the supported range"',
            "wrong rejection",
        )
        return None
    if run.returncode:
        raise ValueError(run.stderr.decode())
    c.verify.require(len(run.stderr.splitlines()) == 5, "missing repeated call")
    return run.stdout


def check(args):
    if args.save:
        args.save.mkdir(parents=True)
    print(
        "case\tbackend\tprecision\tschedule\tstatus\tvalue_error\tpolicy_error\tslots\tchanged\troot_changes"
    )
    disagreements = 0
    for name, graph in cases():
        truth = {rule: c.reference.solve(graph, rule) for rule in c.RULES}
        first = {}
        methods = [("packed", "f64", "separate")]
        methods.extend(
            (args.backend, p, s) for p in ("f64", "f32") for s in c.SCHEDULES
        )
        for backend, precision, schedule in methods:
            result = call(args, name, graph, backend, precision, schedule)
            head = [name, backend, precision, schedule]
            if result is None:
                print(*head, "rejected", "-", "-", "-", "-", "-", sep="\t")
                continue
            c.verify.require(
                first.setdefault((backend, precision), result) == result,
                "schedules differ",
            )
            report = c.Summary()
            rows = c.verify.decode(result.decode(), c.RULES)
            status = "checked" if precision == "f64" else "approximate"
            for rule, row in rows.items():
                report.compare("-".join(head), graph, rule, row, truth[rule])
                if precision == "f64":
                    try:
                        with contextlib.redirect_stdout(sys.stderr):
                            c.verify.Report().compare(
                                name, graph, rule, row, truth[rule]
                            )
                    except ValueError as error:
                        status = "failed"
                        print(*head, rule, error, file=sys.stderr)
            disagreements += int(status == "failed")
            print(
                *head,
                status,
                report.value_error,
                report.policy_error,
                report.slots,
                report.changed,
                report.root_changes,
                sep="\t",
            )
    if disagreements:
        sys.exit(
            f"{disagreements} binary64 reports disagree with the independent reference"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--backend", choices=["simulate", "cuda"], default="simulate")
    parser.add_argument("--save", type=Path)
    check(parser.parse_args())
