"""Recompute history and population breakpoints after the veto study."""

import argparse
import csv
import gzip
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import chain
from pathlib import Path

import pilot
import policy
from front import SIZE, require
from measure import render
from pilot import HERE, VETO

THRESHOLDS = (-3, -2, -1, 0)  # Twentieths
UNIT = 1024 * 8
LAWS = policy.LAWS


def keep(net, count, cut):
    return 20 * net > cut * count


def choose(totals):
    """Equal population weights and a stricter cut on ties."""
    return max(THRESHOLDS, key=lambda t: (sum(totals[t]), t))


def develop(records):
    rules = ("base", "uniform", "edge", "split", "cue", "cue3")
    scores = defaultdict(Counter)
    for pool in pilot.samples(records):
        for method in rules:
            for law in (0, 1):
                hits = defaultdict(list)
                for cues, blocks, gain, severity in pool:
                    bit = cues[law]
                    allocation = {
                        "base": (),
                        "uniform": (0,) * 4,
                        "edge": (1,) * 4,
                        "split": (0, 1, 0, 1),
                        "cue": (bit,) * 4,
                        "cue3": (bit, 1 - bit, bit, bit),
                    }[method]
                    pairs = [blocks[h][k] for k, h in enumerate(allocation)]
                    n = sum(x for x, _ in pairs)
                    net = sum(y for _, y in pairs)
                    for t in THRESHOLDS:
                        if method == "base" or keep(net, n, t):
                            s = scores[method, t, law]
                            s.update(switches=1, gain=gain[law])
                            hits[t].append(severity[law])
                for t, labels in hits.items():
                    scores[method, t, law].update(
                        certain=int(max(labels) > 0), possible=int(max(labels) >= 0)
                    )
    rows, selected = [], {}
    for method in rules:
        totals = {
            t: tuple(scores[method, t, i]["gain"] for i in (0, 1)) for t in THRESHOLDS
        }
        if method in ("cue", "edge"):
            selected[method] = choose(totals)
        for t, (u, e) in totals.items():
            if method == "base" and t != -2:
                continue
            a, b = (scores[method, t, i] for i in (0, 1))
            scale = 1e6 / (8192 * UNIT)
            rows.append(
                (
                    method,
                    "-" if method == "base" else t / 20,
                    a["switches"],
                    b["switches"],
                    u * scale,
                    e * scale,
                    (u + e) * scale / 2,
                    b["certain"],
                    b["possible"],
                    int(t == selected.get(method)),
                )
            )
    return selected, render(
        "method cut u_kept e_kept u_gain e_gain equal_gain e_certain e_possible selected",
        rows,
    )


def pools(path):
    """Read the archived groups of active pools. Inactive pools have zero gain."""
    with gzip.open(path, "rt", encoding="ascii") as src:
        cost, history, switches = Counter(), (), []
        for line in src:
            if line.startswith("H 0 "):
                if switches:
                    yield history, switches
                switches = []
                history = tuple(
                    policy.history(iter([h]), law, int(h.split()[2]), cost)
                    for law, h in enumerate((line, next(src)))
                )
                continue
            require(history and line.startswith("N "), "switch")
            blocks = []
            for law in (0, 1):
                n = net = discarded = pending = 0
                for k in range(4):
                    tag, *rest = next(src).split()
                    rule, idx, _, count, g, partial, _ = map(int, rest)
                    require(tag == "B" and (rule, idx) == (law, k), "block")
                    n += count
                    net += g
                    discarded += partial
                    pending += int(partial > 0)
                blocks.append((n, net, discarded, pending))
            scores = []
            for law in (0, 1):
                first = next(src)
                scores.append(
                    policy.audit(chain([first], src), law, int(first.split()[2]), cost)
                )
            switches.append((blocks, scores))
        if switches:
            yield history, switches


def decision(block, t):
    n, net, _, pending = block
    accepted = keep(net, n, t)
    # Complete each discarded pair hypothetically at the most adverse value.
    extreme = net + (-2 if accepted else 2) * pending
    return accepted, keep(extreme, n + pending, t) != accepted


def crossing(start, end):
    """Domain where linear interpolation is strictly positive."""
    if start == end == 0:
        return "tie", None
    if min(start, end) > 0:
        return "all", None
    if max(start, end) <= 0:
        return "none", None
    return (">" if start < end else "<"), Fraction(start, start - end)


def line(values, n):
    """Paired root and local standard error over pools including zeros."""
    require(n > 1 and 0 < len(values) <= n, "pool count")
    a, b = map(sum, zip(*values, strict=True))
    op, x = crossing(a, b)
    if x is None:
        return op, "-", "-"
    # Centered residuals sum to zero at a crossing.
    ss = sum((b * u - a * v) ** 2 for u, v in values)
    return op, float(x), math.sqrt(n * ss / (n - 1)) / (b - a) ** 2


def boundaries(panel, n, gains, comparisons):
    for name, control in comparisons:
        for model in ("swap", "flip"):
            other = name.replace("cue", model)
            corners = list(
                zip(
                    *(
                        (
                            v - w
                            for v, w in zip(
                                gains[key, law], gains[control, law], strict=True
                            )
                        )
                        for law in (0, 1)
                        for key in (name, other)
                    ),
                    strict=True,
                )
            )
            clean = [(u, e) for u, _, e, _ in corners]
            equal = [(u + e, v + f) for u, v, e, f in corners]
            scale = 1e6 / (n * UNIT)
            yield (
                panel,
                name,
                control,
                model,
                *(sum(z) * scale for z in zip(*corners, strict=True)),
                *line(clean, n),
                *line(equal, n),
            )


def measure(path, selected):
    totals, gains = defaultdict(Counter), defaultdict(list)
    for history, switches in pools(path):
        for law in (0, 1):
            bit = history[law].cue
            for group, cut in (("", -2), ("_pilot", selected["cue"])):
                methods = {
                    "edge": (1, selected["edge"] if group else -2),
                    "cue": (bit, cut),
                    "swap": (history[1 - law].cue, cut),
                    "flip": (1 - bit, cut),
                }
                if not group:
                    methods["base"] = (None, None)
                for name, (rule, t) in methods.items():
                    key = (name + group, law)
                    c = totals[key]
                    score = 0
                    labels = []
                    for blocks, audits in switches:
                        accepted = True
                        if rule is not None:
                            block = blocks[rule]
                            accepted, fragile = decision(block, t)
                            c.update(
                                pairs=block[0],
                                discarded=block[2],
                                pending=block[3],
                                fragile=int(fragile),
                                recheck_moves=4096,
                            )
                        if accepted:
                            first, last = audits[law]
                            score += first.net
                            labels.append(last.severity)
                    c.update(
                        history_moves=history[law].moves
                        if name not in ("base", "edge")
                        else 0,
                        certain=int(1 in labels),
                        possible=int(0 in labels or 1 in labels),
                        switches=len(labels),
                        changed=int(bool(labels)),
                        gain=score,
                    )
                    gains[key].append(score)
    return totals, gains


def compare(totals):
    """Check original aggregate counts and costs before interpreting changes."""
    for filename, names in (
        ("quality", "switches changed certain_pools possible_pools"),
        ("work", "extra_steps extra_pairs discarded history_moves"),
    ):
        with (VETO / f"{filename}.tsv").open() as src:
            for row in csv.DictReader(src, delimiter="\t"):
                name, law = row["method"], LAWS.index(row["law"])
                if name not in ("base", "cue", "edge", "swap"):
                    continue
                c = totals[row.get("panel", "both")][name, law]
                if filename == "quality":
                    require(
                        row["gain"] == format(c["gain"] / (2 * SIZE * UNIT), ".9g"),
                        "gain",
                    )
                    expected = [
                        c[key] for key in ("switches", "changed", "certain", "possible")
                    ]
                else:
                    history = (
                        totals[row["panel"]]["cue", law]["history_moves"]
                        if name == "edge"
                        else c["history_moves"]
                    )
                    expected = [c["recheck_moves"], c["pairs"], c["discarded"], history]
                require(
                    [int(row[k]) for k in names.split()] == expected,
                    f"{name} {filename}",
                )


def evaluate(records, selected):
    pilot.check(VETO / "records.sha256", records, ("a.txt.gz", "b.txt.gz"))
    comparisons = (
        ("cue", "base"),
        ("cue", "edge"),
        ("cue", "edge_pilot"),
        ("cue_pilot", "base"),
        ("cue_pilot", "edge_pilot"),
    )
    totals, combined, rows = {}, defaultdict(list), []
    for p in "ab":
        totals[p], gains = measure(records / f"{p}.txt.gz", selected)
        rows.extend(boundaries(p, SIZE, gains, comparisons))
        for key, values in gains.items():
            combined[key].extend(values)
    totals["both"] = {k: totals["a"][k] + totals["b"][k] for k in combined}
    compare(totals)
    rows.extend(boundaries("both", 2 * SIZE, combined, comparisons))
    columns = "switches changed certain possible history_moves recheck_moves pairs discarded pending fragile"
    quality = [
        (
            method,
            LAWS[law],
            c["gain"] * 1e6 / (2 * SIZE * UNIT),
            *(c[k] for k in columns.split()),
        )
        for (method, law), c in sorted(totals["both"].items())
    ]
    return {
        "effects.tsv": render("method law gain " + columns, quality),
        "boundaries.tsv": render(
            "panel method against error u_clean u_wrong e_clean e_wrong q_op q q_se p_op p p_se",
            rows,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--veto", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    selected, table = develop(args.evidence)
    reports = {"pilot.tsv": table, **evaluate(args.veto, selected)}
    for name, result in reports.items():
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            (args.out / name).write_text(result)
        else:
            require((HERE / name).read_bytes() == result.encode(), f"changed {name}")


if __name__ == "__main__":
    main()
