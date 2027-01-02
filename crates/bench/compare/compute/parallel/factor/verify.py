"""Compare the packed executable with the independent finite-graph oracle."""

import argparse
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import fixtures
import generate
import reference

RULES = ("prior", "max", "forward", "reverse")
FIELDS = ("values", "q", "policy", "best", "mode")
EPS = 2e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decode(text, rules=RULES):
    rows = text.splitlines()
    require(len(rows) == len(rules) * 6, "wrong reply length")
    result = {}
    for i, rule in enumerate(rules):
        first = i * 6
        require(rows[first] == rule, "wrong rule order")
        result[rule] = {
            key: list(map(int if key in ("best", "mode") else float, row.split()))
            for key, row in zip(FIELDS, rows[first + 1 : first + 6], strict=True)
        }
    return result


def run(worker, encoded):
    p = subprocess.run(
        [worker], input=encoded, text=True, capture_output=True, timeout=30, check=True
    )
    require(not p.stderr, "unexpected diagnostic")
    return decode(p.stdout)


def validate(graph, rule, result):
    n, a = len(graph["states"]), len(graph["actions"])
    require(set(result) == set(FIELDS), "missing field")
    for field in FIELDS:
        dim = a if field in ("policy", "q") else n
        require(len(result[field]) == dim, f"wrong length of {field}")
        if field not in ("best", "mode"):
            require(all(map(math.isfinite, result[field])), f"nonfinite {field}")
    start = 0
    for i, (*_, stop) in enumerate(graph["states"]):
        for key, target in (("q", "best"), ("policy", "mode")):
            row = result[key][start:stop]
            pick = result[target][i]
            require(
                type(pick) is int and pick == (row.index(max(row)) if row else -1),
                f"inconsistent {target} at {i}",
            )
        if start != stop:
            pi = result["policy"][start:stop]
            require(
                min(pi) >= 0 and abs(math.fsum(pi) - 1) <= EPS, "invalid probabilities"
            )
            if rule == "reverse":
                require(min(pi) > 0, "lost support")
            if rule == "max":
                require(
                    pi[result["best"][i]] == 1 and pi.count(0) == len(pi) - 1,
                    "nonmaximal policy",
                )
        start = stop


@dataclass
class Report:
    graphs: int = 0
    states: int = 0
    actions: int = 0
    outcomes: int = 0
    numeric: int = 0
    slots: int = 0
    changes: int = 0
    value_error: float = 0
    policy_error: float = 0
    changed_gap: float = 0

    def count(self, graph):
        self.graphs += 1
        self.states += len(graph["states"])
        self.actions += len(graph["actions"])
        self.outcomes += len(graph["outcomes"])

    def compare(self, name, graph, rule, test, truth):
        validate(graph, rule, test)
        validate(graph, rule, truth)
        for key in ("q", "values", "policy"):
            for i, (x, y) in enumerate(zip(test[key], truth[key], strict=True)):
                error = abs(x - y) / max(1, abs(y))
                require(error <= EPS, f"{name} {rule} {key}[{i}]: {x} vs {y}")
                if key == "policy":
                    self.policy_error = max(self.policy_error, error)
                else:
                    self.value_error = max(self.value_error, error)
                self.numeric += 1
        for key, target in (("q", "best"), ("policy", "mode")):
            start = 0
            for i, (*_, stop) in enumerate(graph["states"]):
                x, y = test[target][i], truth[target][i]
                if x != y:
                    score = truth[key][start:stop]
                    gap = score[y] - score[x]
                    require(
                        gap <= 2 * EPS * max(1, abs(score[y])),
                        f"{name} {rule} {target}[{i}] shifted by {gap}",
                    )
                    print(f"{name} {rule} {target}[{i}] {y} -> {x} gap={gap}")
                    self.changes += 1
                    self.changed_gap = max(gap, self.changed_gap)
                self.slots += 1
                start = stop


def root_assertions(data):
    def weak(d):
        return 1 / (1 + d + math.hypot(1, d))

    child = 500 * (2 - 5 * weak(5 * math.sqrt(500))) / 501
    left = weak((child - 1) * math.sqrt(1002))
    value = 1002 * (left + (1 - left) * child) / 1003
    for rule, path, expected in (
        ("reverse", "credits", value),
        ("max", "credits", 1002 * 1000 / (1003 * 501)),
        ("max", "complete", 2),
    ):
        require(
            abs(data[path][rule]["values"][0] - expected) <= EPS,
            f"binary law for {rule}",
        )
    for name, pair in (
        ("paths", [0, 1]),
        ("pooled", [1, 1]),
        ("exact", [1, 1]),
        ("memory", [0, 1]),
    ):
        require(data[name]["max"]["q"][:2] == pair, f"wrong continuation for {name}")
    for name in ("paths", "lanes"):
        for solution in data[name].values():
            require(
                solution["q"] == data[name]["prior"]["q"],
                "unshared action scores changed",
            )
    for rule in RULES:
        require(
            data["pooled"][rule] == data["exact"][rule],
            "lossless merge changed solution",
        )


def verify(worker):
    report = Report()
    tables = {}
    for name, graph in fixtures.graphs():
        encoded = generate.text(graph)
        require(name not in tables, "duplicate example name")
        tables[name] = run(worker, encoded)
        report.count(graph)
        for rule in reversed(RULES):
            result = reference.solve(graph, rule)
            require(encoded == generate.text(graph), "changed model input")
            report.compare(name, graph, rule, tables[name][rule], result)
    root_assertions(tables)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    print(verify(parser.parse_args().worker.resolve()))
