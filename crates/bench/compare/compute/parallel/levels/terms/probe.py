"""Check the split accumulators against the independent public reference."""

import argparse
import contextlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import boundary
import compare as c


def extra():
    # Vary signs independently of rewards. Keep the original root slot labels.
    for name, x, mass, v, second in [
        ("signed", 2**60, 3, -1, -0.5),
        ("narrow", 2**60, 1, 1, 1 + 2**-40),
        ("thirds", 2**60 + 1024, 2, 1, 0.5),
    ]:
        yield (
            name,
            {
                "levels": [0, 1, 3],
                "states": [(0, 0, 1, 2), (1, 1, 1, 2), (-1, 1, 1, 2)],
                "actions": [(1, 2), (1, 3)],
                "outcomes": [(1, mass * x, v, 1), (mass, -x, -v, 2), (1, second, 0, 1)],
            },
        )


def probe(args):
    if args.save:
        args.save.mkdir(parents=True)
    errors = 0
    print(
        "case\tbackend\tprecision\tschedule\tstatus\tvalue_error\tpolicy_error\tchanged\troot_changes"
    )
    methods = [("packed", "f64", "separate")]
    methods.extend((args.backend, p, s) for p in ("f64", "f32") for s in c.SCHEDULES)
    for name, graph in [*boundary.cases(), *extra()]:
        first = {}
        truth = {rule: c.reference.solve(graph, rule) for rule in c.RULES}
        for backend, precision, schedule in methods:
            fields = [name, backend, precision, schedule]
            data = boundary.call(args, name, graph, backend, precision, schedule)
            if data is None:
                print(*fields, "rejected", "-", "-", "-", "-", sep="\t")
                continue
            c.verify.require(
                first.setdefault((backend, precision), data) == data, "schedule changed"
            )
            report = c.Summary()
            status = "checked" if precision == "f64" else "approximate"
            for rule, row in c.verify.decode(data.decode(), c.RULES).items():
                report.compare("-".join(fields), graph, rule, row, truth[rule])
                if precision == "f64":
                    try:
                        with contextlib.redirect_stdout(sys.stderr):
                            c.verify.Report().compare(
                                name, graph, rule, row, truth[rule]
                            )
                    except ValueError as error:
                        status = "failed"
                        print(*fields, rule, error, file=sys.stderr)
            errors += int(status == "failed")
            print(
                *fields,
                status,
                report.value_error,
                report.policy_error,
                report.changed,
                report.root_changes,
                sep="\t",
            )
    if errors:
        sys.exit(f"{errors} binary64 reports disagree with the independent reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--backend", choices=["simulate", "cuda"], default="simulate")
    parser.add_argument("--save", type=Path)
    probe(parser.parse_args())
