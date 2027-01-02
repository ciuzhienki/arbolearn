"""Replay the independent review cases, including solver-specific errors."""

import argparse
import subprocess
from pathlib import Path

import fixtures
import generate
import reference
from verify import RULES, Report, decode, require


def cases():
    tiny = float.fromhex("0x1p-1074")
    yield "unequal", fixtures.menu([744, 0], [3 * tiny, 2]).graph, ()
    yield "split", fixtures.menu([1.6, 1.6, 0], [3 * tiny, 2 * tiny, 2]).graph, ()
    yield "erased", fixtures.menu([0, 0, 0], [tiny, 1.5, 1]).graph, RULES
    yield "overflow", fixtures.menu([1, 0], [1, 1], 1e-310).graph, ()
    yield "posterior", fixtures.menu([0, 1000], [tiny, 1]).graph, ("reverse",)
    yield (
        "tie",
        {
            "levels": [0, 1, 2],
            "states": [(0, 0, 2**-54, 2), (0, 1, 1, 2)],
            "actions": [(1, 1), (1, 11)],
            "outcomes": [(1, 0.3, 0, 1)] + [(1, int(i < 3), 0, 1) for i in range(10)],
        },
        (),
    )
    for w in (1, 3):
        yield (
            f"offset{w}",
            {
                "levels": [0, 1, 2],
                "states": [(0, 0, 1, 2), (1, 1, 1, 2)],
                "actions": [(1, 2), (1, 3)],
                "outcomes": [(1, w * 2**60, 1, 1), (w, -(2**60), 1, 1), (1, 0.5, 0, 1)],
            },
            (),
        )


def check(worker):
    summary = Report()
    failed = []
    for name, graph, errors in cases():
        summary.count(graph)
        for rule in RULES:
            p = subprocess.run(
                [worker, rule],
                input=generate.text(graph),
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            try:
                truth = reference.solve(graph, rule)
            except ArithmeticError:
                require(
                    rule in errors
                    and p.returncode == 1
                    and not p.stdout
                    and "positive mass disappeared" in p.stderr,
                    f"unexpected error for {name} {rule}",
                )
                failed.append((name, rule))
                continue
            require(
                rule not in errors and p.returncode == 0 and not p.stderr,
                f"worker rejection: {name} {rule}",
            )
            result = decode(p.stdout, [rule])[rule]
            summary.compare(name, graph, rule, result, truth)
    require(
        len(failed) == 5, "expected four erased prior rows and one erased posterior"
    )
    return summary, failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    result, rejected = check(parser.parse_args().worker.resolve())
    print(result)
    print("Matched domain rejections", rejected)
