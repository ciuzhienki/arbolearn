"""Check five two-action menus against the original packed program."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

from terms import score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "factor"))
import generate
import reference
from verify import decode, require


def menu(a, rows, value=0, penalty=1):
    return {
        "levels": [0, 1, 2],
        "states": [(0, 0, penalty, 2), (value, 1, 1, 2)],
        "actions": [(1, 1), (1, len(rows) + 1)],
        "outcomes": [(1, a, 0, 1), *rows],
    }


def cases():
    # Expected B scores by hand and in the packed implementation.
    yield (
        "split",
        menu(0.1, [(1, 0.1, 0, 1)] * 3, 0, 2.0**-56),
        0.1,
        math.nextafter(0.1, math.inf),
    )
    yield "offset", menu(2, [(1, 5 * 2**60, 1, 1), (5, -(2**60), 1, 1)], 1), 1, 129
    for name, b, target in (
        ("base", 7, 0),
        ("neighbor", math.nextafter(7.0, math.inf), math.nextafter(-128.0, 0.0)),
    ):
        yield name, menu(-64, [(1, 7 * 2**60, 0, 1), (b, -(2**60), 0, 1)]), target, 0
    x = 1.2e308
    yield "mean", menu(1e308, [(1, x, 1, 1), (1, 0, 0, 1)], x, x), x, None


def check(worker):
    for name, graph, target, observed in cases():
        values = [0, graph["states"][1][0]]
        rows = graph["outcomes"]
        q = [score(rows[:1], values), score(rows[1:], values)]
        require(q[1] == target, f"{name} integer check")
        for rule in ("max", "forward"):
            truth = reference.solve(graph, rule)
            require(q == truth["q"], f"{name} rational check")
            result = subprocess.run(
                [worker, rule],
                input=generate.text(graph),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if observed is None:
                require(
                    result.returncode == 1
                    and not result.stdout
                    and "nonfinite expected return" in result.stderr,
                    f"{name} expected the historical rejection",
                )
                print(name, rule, "reference", q, "packed rejected")
                continue
            result.check_returncode()
            out = decode(result.stdout, [rule])[rule]
            require(out["q"] == [q[0], observed], f"{name} packed scores")
            expected = q.index(max(q))
            require(
                truth["best"][0] == expected and out["best"][0] == 1,
                f"{name} best action",
            )
            if rule == "max":
                require(
                    truth["policy"][expected] == 1 and out["policy"] == [0, 1],
                    f"{name} hard readout",
                )
            if rule == "forward" and name == "split":
                require(
                    truth["policy"] == [0.5, 0.5]
                    and math.isclose(
                        out["policy"][1], 1 / (1 + math.exp(-1)), rel_tol=1e-15
                    ),
                    "one-unit scaled gap",
                )
            print(
                name,
                rule,
                "reference",
                q,
                "packed",
                out["q"],
                "B probability",
                truth["policy"][1],
                out["policy"][1],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    check(parser.parse_args().worker.resolve())
