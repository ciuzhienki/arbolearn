"""Audit repeated readouts and report conservative paired intervals from the raw files."""

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from jobs import CHECKS, COUNTS, SHAPES, TASKS, requests, require


def interval(ratios):
    ordered = sorted(ratios)
    n = len(ordered)
    tails = 0
    k = 0
    while k < n:
        tails += math.comb(n, k)
        if 2 * 12 * 20 * tails > 2**n:
            break
        k += 1
    if not k:
        return 0.0, math.inf
    return ordered[k - 1], ordered[n - k]


def read(path, lines, *, cuda=False):
    outputs = {}
    samples = {}
    with path.open() as stream:
        header = "case\ttask\tarm\tns\twords\thash\tretained\n"
        require(next(stream, None) == header, f"bad header in {path}")
        for request in lines:
            label, mode, *_, pattern, order = request.split()
            retained = None
            tasks = TASKS + CHECKS if mode == "check" else TASKS
            for task in tasks:
                key = label, task
                require(key not in samples, f"duplicate request {key}")
                times = [0, 0]
                for arm in order.split(","):
                    fields = next(stream, "").strip().split("\t")
                    require(
                        len(fields) == 7 and fields[:3] == [label, task, arm],
                        f"out of order or missing {key} in {path}",
                    )
                    _, _, _, ns, words, digest, size = fields
                    # The depth-one CUDA plan has no retained tree buffers.
                    tree_size = int(size)
                    require(
                        min(int(ns), int(words)) > 0
                        and (
                            tree_size == 0
                            if cuda and pattern == "one"
                            else tree_size > 0
                        )
                        and re.fullmatch("[a-f0-9]{16}", digest),
                        f"invalid measurements for {key}",
                    )
                    if retained is None:
                        retained = size
                    output = int(words), digest, int(size)
                    require(
                        retained == size and outputs.setdefault(key, output) == output,
                        f"inconsistent result for {key}",
                    )
                    times[int(arm)] += int(ns)
                samples[key] = tuple(times)
        require(next(stream, None) is None, f"unexpected extra row in {path}")
    return outputs, samples


def summarize(samples):
    cells = defaultdict(list)
    per_world = defaultdict(list)
    for (case, task), (a, b) in samples.items():
        world, shape = case.rsplit("-", 1)
        if task in TASKS:
            cells[shape, task].append((b / a, (b - a) / 2000))
            per_world[world, "all"].append(b / a)
            if task != "soft":
                per_world[world, "point"].append(b / a)
    outcomes = defaultdict(list)
    for (world, outcome), ratios in per_world.items():
        width = len(TASKS) - int(outcome == "point")
        require(len(ratios) == len(SHAPES) * width, f"incomplete {world}")
        outcomes[outcome].append(geometric_mean(ratios))
    return outcomes, cells


def risk(cells):
    count = 0
    n = 0
    severe = set()
    worst = (0.0, "", "")
    for key, values in sorted(cells.items()):
        ratios, excess = zip(*values)
        count += sum(r > 1.10 and dt > 5 for r, dt in values)
        n += len(values)
        worst = max(worst, (median(ratios), *key))
        if median(ratios) > 1.10 and median(excess) > 5:
            severe.add(key)
    return severe, count, n, worst


def report(directory, backend, phase, *, fresh=False, details=False):
    key = (directory / f"{phase}.key").read_bytes()
    lines = list(requests(key, phase, fresh=fresh))
    require(
        (directory / f"{phase}.in").read_text() == "".join(r + "\n" for r in lines),
        f"changed requests for {phase}",
    )
    reference = None
    decision = {}
    for pair in ("aa", "ab"):
        path = directory / backend / f"{phase}-{pair}.tsv"
        checked, samples = read(path, lines, cuda=backend == "gpu")
        if reference is None:
            reference = checked
        require(checked == reference, f"control mismatch in {path}")
        outcomes, cells = summarize(samples)
        bounds = {k: interval(v) for k, v in outcomes.items()}
        severe, count, n, worst = risk(cells)
        words = sum(x[0] for x in checked.values())
        peak = max(x[2] for x in checked.values())
        print(backend, phase, pair, "words", words, "max_bytes", peak)
        for outcome, values in outcomes.items():
            low, high = bounds[outcome]
            p95 = sorted(values)[math.ceil(0.95 * len(values)) - 1]
            print(
                f"{outcome} {median(values):.5f} [{low:.5f}, {high:.5f}] "
                f"p95 {p95:.5f} max {max(values):.5f}"
            )
        print(f"harm {count}/{n} worst {worst} flagged {sorted(severe)}")
        if details:
            for (shape, task), values in sorted(cells.items()):
                ratios, dt = zip(*values)
                print("cell", shape, task, median(ratios), median(dt))
        if pair == "aa":
            decision["control"] = all(
                0.97 <= median(v) <= 1.03 for v in outcomes.values()
            )
        else:
            decision.update(
                faster=bounds["point"][1] < 0.90,
                safe=bounds["all"][1] < 1.05,
                flags=severe,
            )
    return decision


def audit(path, backends, phases, **kwargs):
    qualifies = []
    safe = True
    for backend in backends:
        results = {phase: report(path, backend, phase, **kwargs) for phase in phases}
        if not {"a", "b"}.issubset(results):
            continue
        a, b = results["a"], results["b"]
        repeated = a["flags"] & b["flags"]
        if repeated:
            print(backend, "repeated harms", sorted(repeated))
        safe &= not repeated and all(p["safe"] and p["control"] for p in (a, b))
        if a["faster"] and b["faster"]:
            qualifies.append(backend)
    if set(backends) == {"arm", "cpu", "gpu"} and {"a", "b"}.issubset(phases):
        print("fast", qualifies, "safe", safe, "advance", bool(qualifies and safe))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--backend", nargs="+", default=["arm", "cpu", "gpu"])
    cli.add_argument("--phase", nargs="+", choices=COUNTS, default=list(COUNTS))
    cli.add_argument("--fresh", action="store_true")
    cli.add_argument("--details", action="store_true")
    args = cli.parse_args()
    audit(
        args.directory, args.backend, args.phase, fresh=args.fresh, details=args.details
    )
