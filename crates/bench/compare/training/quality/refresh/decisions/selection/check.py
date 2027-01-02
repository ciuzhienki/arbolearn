"""Rebuild the policy comparisons independently from the archived predictions."""

import csv
import json
import lzma
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = ("mean", "start", "optimal", "regret", "concordance", "gap_mae")
FIXED = {
    "cliff": {"huber": 1152, "ranking": 1408},
    "lake": {"huber": 1408, "ranking": 1536},
    "inventory": {"huber": 512, "ranking": 512},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def predictions(study, row):
    task = row["spec"]["task"]
    for loss, sequence, students in row["trials"]:
        points = dict(sequence)

        def average(steps, points=points):
            rows = zip(*(points[i] for i in steps), strict=True)
            return [math.fsum(v) / len(v) for v in rows]

        for stride, weights, head, partial in students:
            if study == "size" and stride != 128:
                continue
            common = task, loss, str(stride)
            yield common, "final", points[1536]
            yield common, "weights", weights
            if study == "size":
                yield common, "fixed", points[FIXED[task][loss]]
                yield common, "nine", average(range(512, 1537, 128))
                yield common, "two", average((512, 1536))
                yield common, "three", average((512, 1024, 1536))
                yield common, "five", average(range(512, 1537, 256))
                yield common, "late_three", average((1280, 1408, 1536))
            else:
                yield common, "teacher", average(range(1536 - 8 * stride, 1537, stride))
                yield common, "head", head
                yield common, "partial", partial


def evaluate(binary, study, panel, groups):
    # Stream one panel through the public Rust models. No Python transition model enters these calculations.
    keys = []
    with (
        lzma.open(HERE / study / f"{panel}.jsonl.xz") as source,
        tempfile.TemporaryFile("w+") as inputs,
        tempfile.TemporaryFile("w+") as outputs,
    ):
        for line in source:
            row = json.loads(line)
            actions = list(chain.from_iterable(row["legal"]))
            for case, name, vector in predictions(study, row):
                keys.append((*case, name))
                pairs = zip(actions, vector, strict=True)
                print(case[0], *chain.from_iterable(pairs), file=inputs)
        inputs.seek(0)
        subprocess.run([binary], stdin=inputs, stdout=outputs, check=True)
        outputs.seek(0)
        for case, line in zip(keys, outputs, strict=True):
            actions, *scores = line.split()
            require(len(scores) == len(METRICS), "incomplete policy")
            for label in (panel, "both"):
                groups[label, *case].append((actions, *map(float, scores)))
    return len(keys)


def differences(values, reference):
    return [x[1] - y[1] for x, y in zip(values, reference, strict=True)]


def check(study, groups):
    teacher = "teacher" if study == "single" else "nine"
    peers = ("final", teacher) if study == "single" else ("fixed", "three", "final")
    worst = 0.0
    seen = set()
    tests = gains = 0
    with (HERE / study / "summary.tsv").open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = tuple(row[k] for k in ("panel", "task", "loss", "stride", "readout"))
            values = groups[key]
            n = len(values)
            require(key not in seen and n == int(row["n"]) and n in (128, 256), key)
            seen.add(key)

            def verify(label, expected, row=row, key=key):
                nonlocal worst
                error = abs(float(row[label]) - expected)
                require(error <= 5.1e-11, (key, label, expected, row[label]))
                worst = max(worst, error)

            for i, label in enumerate(METRICS, 1):
                verify(label, math.fsum(r[i] for r in values) / n)
            choices = zip(values, groups[*key[:-1], teacher], strict=True)
            verify(
                "changes",
                sum(
                    x != y for a, b in choices for x, y in zip(a[0], b[0], strict=True)
                ),
            )
            for peer in peers:
                prefix = f"vs_{peer}_"
                delta = differences(values, groups[*key[:-1], peer])
                center = math.fsum(delta) / n
                se = math.sqrt(
                    math.fsum((v - center) ** 2 for v in delta) / (n * (n - 1))
                )
                verify(prefix + "delta", center)
                verify(prefix + "se", se)
                verify(prefix + "wins", sum(d > 1e-10 for d in delta))
                verify(prefix + "losses", sum(d < -1e-10 for d in delta))
                verify(prefix + "ties", sum(abs(d) <= 1e-10 for d in delta))
                if study == "single":
                    primary = peer == "final" and key[-1] in (
                        "weights",
                        "teacher",
                        "head",
                    )
                    prefix = ""
                else:
                    primary = (key[-1], peer) in (
                        ("weights", "fixed"),
                        ("nine", "fixed"),
                        ("nine", "three"),
                    )
                if not (primary and key[0] == "both" and key[2:4] == ("huber", "128")):
                    continue
                tests += 1
                bound = statistics.NormalDist().inv_cdf(1 - 0.025 / 9) * se
                verify(prefix + "lower", center - bound)
                verify(prefix + "upper", center + bound)
                positive = all(
                    math.fsum(
                        differences(groups[p, *key[1:]], groups[p, *key[1:-1], peer])
                    )
                    > 0
                    for p in "ab"
                )
                passed = int(positive and center > bound)
                verify(prefix + "improves", passed)
                gains += passed
    require(tests == 9 and seen == set(groups), "missing comparisons")
    print(
        f"{study}: rows={len(seen)} improvements={gains}/{tests} max_error={worst:.4e}"
    )


if __name__ == "__main__":
    for study, expected in (("single", 15360), ("size", 12288)):
        results = defaultdict(list)
        count = sum(evaluate(sys.argv[1], study, panel, results) for panel in "ab")
        require(count == expected, "missing predictions")
        check(study, results)
