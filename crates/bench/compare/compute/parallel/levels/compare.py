"""Check independent full reports on public graphs and a wider synthetic forest."""

import argparse
import contextlib
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "factor"))
import fixtures
import generate
import reference
import verify

RULES = verify.RULES[:3]
SCHEDULES = ("separate", "joint")
REJECT = ("large", "small", "mixed")


def wide(roots, width):
    """Share signed, stochastic continuations among roots of different widths."""
    if roots < 1 or width < 2:
        raise ValueError("supply a positive root count and at least two slots")
    middle = max(3, roots // 2)
    leaf = roots + middle
    states, actions, outcomes = [], [], []
    for s in range(leaf):
        size = max(2, width - s % 17) if s < roots else min(width, 35 + s % 5)
        if s == roots:
            # A positive difference below one binary32 rounding unit.
            for k in range(2):
                outcomes.append((1, 1 + k * 2**-28, 0, leaf))
                actions.append((1, len(outcomes)))
        else:
            for a in range(size):
                key = (s + 1) * 2683 + 59 * a
                count = 1 + key % 3
                for k in range(count):
                    j = key + 127 * k
                    if s < roots and k != 2:
                        child = roots + j % middle
                        d = (-1, 0.5, 0.875)[j % 3]
                    else:
                        child = leaf + j % 7
                        d = (0, -0.75, 1)[j % 3]
                    outcomes.append((1 + j % 7, (j % 2011 - 1005) / 512, d, child))
                actions.append((1 + key % 23, len(outcomes)))
        states.append(((s % 5 - 2) / 8, (s % 4) / 8, 0.25 + s % 3, len(actions)))
    states.extend(((k - 3) / 4, 1, 1, len(actions)) for k in range(7))
    return {
        "levels": [0, roots, leaf, leaf + 7],
        "states": states,
        "actions": actions,
        "outcomes": outcomes,
    }


@dataclass
class Summary:
    accepted: int = 0
    rejected: int = 0
    numeric: int = 0
    value_error: float = 0
    policy_error: float = 0
    slots: int = 0
    changed: int = 0
    root_changes: int = 0
    gap: float = 0

    def compare(self, name, graph, rule, row, truth):
        for field in ("values", "q", "policy"):
            for x, y in zip(row[field], truth[field], strict=True):
                verify.require(math.isfinite(x), "nonfinite report")
                error = abs(x - y) / max(1.0, abs(y))
                if field == "policy":
                    self.policy_error = max(self.policy_error, error)
                else:
                    self.value_error = max(self.value_error, error)
                self.numeric += 1
        start = 0
        for i, (*_, end) in enumerate(graph["states"]):
            for key, pick in (("q", "best"), ("policy", "mode")):
                r = row[key][start:end]
                a, b = row[pick][i], truth[pick][i]
                verify.require(
                    a == (r.index(max(r)) if r else -1), "incorrect first maximum"
                )
                self.slots += 1
                if a != b:
                    gap = truth[key][start + b] - truth[key][start + a]
                    self.gap = max(self.gap, gap)
                    self.changed += 1
                    self.root_changes += int(i < graph["levels"][1])
                    print(name, rule, pick, i, b, a, gap, sep="\t", file=sys.stderr)
            if end != start:
                pi = row["policy"][start:end]
                verify.require(
                    min(pi) >= 0 and abs(math.fsum(pi) - 1) <= 1e-3, "invalid policy"
                )
                if rule == "max":
                    verify.require(
                        pi[row["best"][i]] == 1 and pi.count(0) == len(pi) - 1,
                        "nonmaximal action",
                    )
            start = end
        verify.require(
            len(row["best"]) == len(row["mode"]) == len(graph["states"]), "slot count"
        )


def invoke(args, name, encoded, precision, schedule):
    start = time.monotonic_ns()
    result = subprocess.run(
        [args.worker, args.backend, precision, schedule, str(args.repeats)],
        input=encoded,
        check=False,
        capture_output=True,
        timeout=120,
    )
    elapsed = time.monotonic_ns() - start
    if args.save:
        stem = f"{name}-{precision}-{schedule}"
        (args.save / f"{stem}.out").write_bytes(result.stdout)
        (args.save / f"{stem}.tsv").write_bytes(result.stderr)
        with (args.save / "calls.jsonl").open("a") as f:
            print(
                json.dumps(
                    {
                        "name": stem,
                        "input_sha256": hashlib.sha256(encoded).hexdigest(),
                        "exit": result.returncode,
                        "elapsed_ns": elapsed,
                    }
                ),
                file=f,
            )
    if precision == "f32" and name in REJECT:
        verify.require(
            result.returncode == 1
            and not result.stdout
            and result.stderr.strip()
            == b'Error: "numeric input is outside the supported range"',
            f"unexpected rejection {name}",
        )
        return None
    if result.returncode:
        raise ValueError(f"{name} {precision} {schedule}: {result.stderr.decode()}")
    verify.require(
        len(result.stderr.splitlines()) == args.repeats + 4, "unexpected timing channel"
    )
    return result.stdout


def compare(args):
    if args.save:
        args.save.mkdir(parents=True)
    totals = {
        (precision, schedule): Summary()
        for precision in ("f64", "f32")
        for schedule in SCHEDULES
    }
    graphs = [] if args.wide_only else list(fixtures.graphs())
    graphs.append(("wide", wide(args.roots, args.width)))
    for name, graph in graphs:
        encoded = generate.text(graph).encode()
        truth = {rule: reference.solve(graph, rule) for rule in RULES}
        first = {}
        for (precision, schedule), report in totals.items():
            out = invoke(args, name, encoded, precision, schedule)
            if out is None:
                report.rejected += 1
                continue
            verify.require(
                first.setdefault(precision, out) == out,
                f"schedule changed {name} {precision}",
            )
            report.accepted += 1
            rows = verify.decode(out.decode(), RULES)
            for rule, row in rows.items():
                if precision == "f64":
                    with contextlib.redirect_stdout(sys.stderr):
                        verify.Report().compare(name, graph, rule, row, truth[rule])
                report.compare(
                    f"{name}-{precision}-{schedule}", graph, rule, row, truth[rule]
                )
    print("backend", "precision", "schedule", *asdict(Summary()), sep="\t")
    for (precision, schedule), report in totals.items():
        print(args.backend, precision, schedule, *asdict(report).values(), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--backend", choices=["simulate", "cuda"], default="simulate")
    parser.add_argument("--roots", type=int, default=7)
    parser.add_argument("--width", type=int, default=257)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--wide-only", action="store_true")
    compare(parser.parse_args())
