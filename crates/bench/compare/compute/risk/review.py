# usage: python3 -BS review.py --records DIR [--forward]
"""Audit paired risk records, reproduce the fixed choices, and rebuild all tables."""

import argparse
import csv
import hashlib
import lzma
import math
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from design import BANDS, BLIND, BOUNDS, CAPS, FAMILIES, primary, select, table, tail
from sample import HERE, MODES, PANELS, RUST, digest, fingerprint, seeds

CONTROLS = ("guard", "escape", "fall", "variation")
POLICIES = (
    "uct",
    "whole",
    *CONTROLS,
    *(family + mode for family in FAMILIES for mode in MODES),
)
TOL = 1e-8


def require(ok, why):
    if not ok:
        raise ValueError(why)


def level(seed, draw, band):
    """Reconstruct the first xoshiro256++ variate independently of the collector."""
    mask = 2**64 - 1
    state = seed ^ (4 * draw + band)

    def word(offset):
        z = (state + offset * 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    x = (word(1) + word(4)) & mask
    bits = (((x << 23) | (x >> 41)) + word(1)) & mask
    u = min(((bits >> 11) + 0.5) / 2**53, 1 - 2**-53)
    lo, hi = BOUNDS[band]
    return lo + (hi - lo) * u


def ledger(text, band, state, cap, mode):
    max_len = (35 - state if 24 <= state < 35 else 0) if band < 2 else 18 - state
    data = tuple(map(int, text.split(":")))
    probes, calls, visits, full, waste, skills, duration, late, switches = data
    require(min(data) >= 0 and visits > 0, "negative work or empty vote")
    require(calls + full + waste == cap and waste < 24, "unbalanced primitive ledger")
    require(visits <= full <= 24 * visits, "simulation lengths")
    require(probes <= calls <= max(1, max_len) * probes, "probe lengths")
    require(late <= skills <= probes + visits, "skill count")
    require(skills + late <= duration <= max_len * skills, "illegal skill duration")
    require(duration - skills + probes + visits <= full + calls, "unpaid skill calls")
    require(
        switches < probes + visits and bool(switches) == bool(probes), "work switches"
    )
    if mode != "u":
        share = 50 if mode == "a" else int(mode)
        soft = cap * share // 100
        require(calls < soft + max(1, max_len) and switches <= 1, "allocation limit")
        if mode != "a":
            require(soft <= calls or calls + max_len + 24 > cap, "premature stop")
        if mode == "0":
            require(calls == 0, "unexpected probes")
    return data


def scores(row, band):
    _, _, policy, *values = row
    require(len(policy) == (37 if band < 2 else 18), "invalid policy size")
    for s, action in enumerate(policy):
        skill = band < 2 and 24 <= s < 35 and action == "4"
        require(skill or action in "0123", "illegal command")
    result = tuple(map(float, values))
    require(len(result) == 11 and all(map(math.isfinite, result)), "invalid scores")
    for offset in (0, 6):
        reward, goal, any_fall, repeated, visits = result[offset : offset + 5]
        steps = -reward - 99 * (any_fall + repeated)
        require(0 <= goal <= 1 and 0 <= any_fall <= 1, "probability out of range")
        require(repeated >= -TOL and 1 - TOL <= steps <= 64 + TOL, "unpaid steps")
        require(0 <= visits <= steps + TOL, "unpaid reset occupancy")
    require(
        0 <= result[5] <= 1 and result[5] + result[1] <= 1 + TOL, "stay probability"
    )
    require(
        result[4] >= 1 - TOL and 64 * result[5] <= result[4] + TOL, "reset mismatch"
    )
    return result


@contextmanager
def forward(enabled, count):
    if not enabled:
        yield None
        return
    with TemporaryDirectory() as work:
        binary = Path(work) / "forward"
        subprocess.run([*RUST, HERE / "forward.rs", "-o", binary], check=True)
        args = [binary, str(count)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as child:
            try:
                yield child.stdin
            finally:
                child.stdin.close()
            if child.wait():
                raise ValueError("forward evaluation failed")


def lines(source, checksum, verifier):
    for raw in source:
        checksum.update(raw)
        if verifier:
            verifier.write(raw)
        yield raw.decode("ascii")


def take(records, *prefix):
    row = next(records, None)
    require(row and row[: len(prefix)] == list(map(str, prefix)), f"expected {prefix}")
    return row


class Study:
    def __init__(self):
        self.data = defaultdict(lambda: defaultdict(list))
        self.draws = defaultdict(list)
        self.cost = defaultdict(lambda: [0] * 10)
        self.checks = []
        self.seen = set()

    def case(self, records, panel, draw, band, cap, seed):
        head = take(records, "case", draw, band, cap)
        law, setup, errors, falls = head[4:]
        n = 37 if band < 2 else 18
        require(int(setup) == (1184 if band < 2 else 432), "calibration work")
        require(float(law) == level(seed, draw, band), "law does not match seed")
        require(0 <= int(errors) <= int(setup), "invalid calibration counts")
        require(len(falls) == n and set(falls) <= set("012345678"), "fall counts")
        if cap == CAPS[0]:
            require(law not in self.seen, "repeated motion law")
            self.seen.add(law)
        work = {}
        for mode in MODES:
            tokens = take(records, "calls", mode)[2:]
            require(len(tokens) == n, "incomplete cost ledger")
            work[mode] = [ledger(t, band, s, cap, mode) for s, t in enumerate(tokens)]
        gate = 18 * int(setup) // 1184 if cap == 96 else 0
        work["guard"] = [
            work["a" if int(errors) > gate or int(f) >= 4 else "0"][s]
            for s, f in enumerate(falls)
        ]
        if panel in BLIND:
            for mode, costs in work.items():
                total = self.cost[band, cap, mode]
                total[0] += len(costs)
                for i, col in enumerate(zip(*costs, strict=True), start=1):
                    total[i] += sum(col)
        key = panel, band, cap
        self.draws[key].append((draw, float(law)))
        policies = {}
        for _ in POLICIES:
            row = take(records, "policy")
            name = row[1]
            require(
                name in POLICIES and name not in policies,
                "unexpected or duplicate policy",
            )
            values = scores(row, band)
            policies[name] = (row[2], values)
            self.data[key][name].append(values)
        same = {}
        for policy, values in policies.values():
            require(
                same.setdefault(policy, values) == values,
                "different scores for the same policy",
            )
        variation = "escape" if int(errors) * 6 >= int(setup) else "guard"
        require(policies["variation"] == policies[variation], "variation gate")
        for s, f in enumerate(falls):
            base = "locala" if int(errors) > gate or int(f) >= 4 else "whole"
            require(policies["guard"][0][s] == policies[base][0][s], "guard gate")
            require(
                policies["fall"][0][s]
                in {policies[n][0][s] for n in ("guard", "escape")},
                "fall restriction",
            )
        return head[4:]

    def load(self, folder, seed_values, verifier):
        for panel, seed in seed_values.items():
            start, count = PANELS[panel]
            timing = (folder / f"{panel}.time.tsv").read_text().splitlines()
            for row, name in zip(timing, (*MODES, "other"), strict=True):
                label, a, b = row.split("\t")
                require(
                    label == name and min(int(a), int(b)) > 0, "missing stage timing"
                )
            checksum = hashlib.sha256()
            with lzma.open(folder / f"{panel}.csv.xz") as source:
                records = csv.reader(lines(source, checksum, verifier))
                for draw in range(start, start + count):
                    for band in range(len(BANDS)):
                        small, large = (
                            self.case(records, panel, draw, band, c, seed) for c in CAPS
                        )
                        require(small == large, "unpaired calibration")
                require(next(records, None) is None, "extra records")
            self.checks.append(f"{checksum.hexdigest()}  {panel}.csv\n")

    def costs(self):
        rows = [
            [
                "band",
                "cap",
                "mode",
                "roots",
                "setup",
                "probes",
                "probe_calls",
                "visits",
                "full_calls",
                "fragments",
                "skills",
                "skill_calls",
                "delayed",
                "switches",
            ]
        ]
        for (band, cap, mode), (roots, *work) in self.cost.items():
            setup = 32 if band < 2 else 24
            rows.append(
                (BANDS[band], cap, mode, roots, setup, *(x / roots for x in work))
            )
        return table(rows)

    def matrix(
        self, refs, names=POLICIES, families=FAMILIES, thresholds=(-1000, -1000)
    ):
        rows = [
            [
                "panel",
                "band",
                "cap",
                "policy",
                "n",
                "return",
                "goal",
                "any",
                "repeated",
                "reset_steps",
                "stay",
                "uniform_return",
                "uniform_goal",
                "uniform_any",
                "uniform_repeated",
                "uniform_reset_steps",
                "severe",
                "tail5",
                "reference",
                "delta_return",
                "delta_goal",
                "wins",
                "losses",
                "worst",
                "worst_id",
                "worst_law",
                "introduced",
                "removed",
                "goal_reference",
                "delta_vs_goal",
            ]
        ]
        for band, label in enumerate(BANDS):
            task = "cliff" if band < 2 else "bridge"
            threshold = thresholds[band // 2]
            for cap in CAPS:
                for panels in [(BLIND[0],), (BLIND[1],), BLIND]:
                    group = panels[0] if len(panels) == 1 else "both"
                    keys = [(p, band, cap) for p in panels]
                    ids = [pair for k in keys for pair in self.draws[k]]
                    by_name = {
                        name: [v for k in keys for v in self.data[k][name]]
                        for name in names
                    }
                    for name, cases in by_name.items():
                        family = next(
                            (f for f in families if name.startswith(f)), "local"
                        )
                        ref, goal_ref = refs[task, cap, family]
                        pairs = list(zip(cases, by_name[ref], strict=True))
                        delta = [a[0] - b[0] for a, b in pairs]
                        worst = min(range(len(delta)), key=delta.__getitem__)
                        rows.append(
                            (
                                group,
                                label,
                                cap,
                                name,
                                len(cases),
                                *(fmean(column) for column in zip(*cases, strict=True)),
                                sum(x[0] < threshold for x in cases),
                                tail([x[0] for x in cases]),
                                ref,
                                fmean(delta),
                                fmean(a[1] - b[1] for a, b in pairs),
                                sum(x > TOL for x in delta),
                                sum(x < -TOL for x in delta),
                                delta[worst],
                                *ids[worst],
                                sum(a[0] < threshold <= b[0] for a, b in pairs),
                                sum(b[0] < threshold <= a[0] for a, b in pairs),
                                goal_ref,
                                fmean(
                                    a[1] - b[1]
                                    for a, b in zip(
                                        cases, by_name[goal_ref], strict=True
                                    )
                                ),
                            )
                        )
        return table(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--forward", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--selection", action="store_true")
    group.add_argument("--export", type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    require(fingerprint() == (HERE / "sources.tsv").read_text(), "protocol changed")
    panels = tuple(PANELS)[:2] if args.selection else tuple(PANELS)
    values = seeds(args.seeds, panels)
    count = sum(PANELS[p][1] for p in panels) * len(BANDS) * len(CAPS) * len(POLICIES)
    study = Study()
    with forward(args.forward, count) as verifier:
        study.load(args.records, {p: values[p] for p in panels}, verifier)
    refs, selection = select(study.data)
    if args.selection:
        print(selection, end="")
        return
    require(
        selection == (HERE / "selection.tsv").read_text(), "fixed reference changed"
    )
    require(
        digest(HERE / "selection.tsv")
        == (HERE / "selection.sha256").read_text().split()[0],
        "selection digest",
    )
    results = {
        "records.sha256": "".join(study.checks),
        "costs.tsv": study.costs(),
        "matrix.tsv": study.matrix(refs),
        "primary.tsv": primary(study.data, refs),
    }
    if args.export:
        args.export.mkdir()
    for name, text in results.items():
        if args.export:
            (args.export / name).write_text(text)
        else:
            require((HERE / name).read_text() == text, f"report mismatch in {name}")
    suffix = " and independent forward scores" if args.forward else ""
    print(f"Verified {count} policies, ledgers, tables{suffix}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"risk review failed: {error}")
