"""Compare all three CPU policy reports with the high precision oracle."""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "factor"))
import reference
import verify

RULES = verify.RULES[:3]


def read(text):
    lines = text.splitlines()
    levels, states, actions, outcomes = map(int, lines[0].split())
    graph = {"levels": list(map(int, lines[1].split()))}
    verify.require(len(graph["levels"]) == levels + 1, "level count")
    i = 2
    for key, n in (("states", states), ("actions", actions), ("outcomes", outcomes)):
        rows = []
        for line in lines[i : i + n]:
            *floats, index = line.split()
            rows.append((*map(float, floats), int(index)))
        graph[key] = rows
        i += n
    verify.require(i == len(lines), "row count")
    return graph


def check(examples, worker):
    checks = {method: verify.Report() for method in ("packed", "simulate")}
    for i in range(12):
        text = subprocess.check_output([examples, str(i)], text=True, timeout=10)
        g = read(text)
        truth = {rule: reference.solve(g, rule) for rule in RULES}
        for method, report in checks.items():
            schedule = "joint" if method == "simulate" else "separate"
            p = subprocess.run(
                [worker, method, "f64", schedule, "0"],
                input=text,
                text=True,
                capture_output=True,
                timeout=10,
                check=True,
            )
            rows = verify.decode(p.stdout, RULES)
            report.count(g)
            for rule in RULES:
                report.compare(f"{i}-{method}", g, rule, rows[rule], truth[rule])
    for method, report in checks.items():
        print(method, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--worker", type=Path, required=True)
    args = p.parse_args()
    check(args.examples, args.worker)
