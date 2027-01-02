# usage: python3 -BS audit.py --records DIR [--forward] [--details DIR]
"""Audit the reuse study. Optionally reconstruct policies and scores independently."""

import argparse
import csv
import hashlib
import lzma
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from design import (
    BANDS,
    BLIND,
    CAPS,
    FIXED,
    TASKS,
    average,
    bootstrap,
    bounds,
    table,
    tail,
)
from fresh import HERE, PANELS, check
from review import Study, forward, ledger, level, lines, require, scores, take
from sample import MODES, RUST, digest

FAMILIES = (
    "old",
    "first",
    "inner",
    "inside",
    "after",
    "later",
    "plain",
    "joint",
    "extra",
    "tail",
)
NAMES = tuple(f + m for f in FAMILIES for m in MODES)
LIMITS = (-1000, -200)


def extended(token, band, s, cap, mode):
    fields = token.split(":")
    core = ledger(":".join(fields[:9]), band, s, cap, mode)
    extra = tuple(map(int, fields[9:]))
    direct, later, early, unused, lost_goals, lost_falls, falls, goals = extra
    probes, calls, visits, full, waste, skills, duration, delayed, _ = core
    require(min(extra) >= 0 and early <= visits, "early termination")
    require(
        early <= unused <= 23 * early and full + unused == 24 * visits, "lost depth"
    )
    require(direct + duration + later == calls + full, "reused samples")
    require(direct + skills == probes + visits, "command count")
    require(lost_goals + lost_falls <= waste, "censored events")
    require(
        goals >= early and falls >= delayed and goals + falls <= calls + full,
        "outcomes",
    )
    return core + extra


class Replay(Study):
    def __init__(self):
        super().__init__()
        self.cost = defaultdict(lambda: [0] * 18)

    def case(self, records, panel, draw, band, cap, seed):
        _, _, _, _, law, paid = take(records, "case", draw, band, cap)
        n = 37 if band < 2 else 18
        require(
            float(law) == level(seed, draw, band)
            and int(paid) == (1184 if n == 37 else 432),
            "setup",
        )
        if cap == 96:
            require(law not in self.seen, "repeated law")
            self.seen.add(law)
        _, setup = take(records, "setup")
        require(setup, "missing setup")
        for mode in MODES:
            tokens = take(records, "calls", mode)[2:]
            require(len(tokens) == n, "wrong number of roots")
            costs = [
                extended(token, band, s, cap, mode) for s, token in enumerate(tokens)
            ]
            if panel in BLIND:
                sums = self.cost[band, cap, mode]
                sums[0] += n
                for j, values in enumerate(zip(*costs, strict=True), 1):
                    sums[j] += sum(values)
            evidence = take(records, "evidence", mode)
            require(len(evidence) == 6 and evidence[2], "missing evidence")
        key = panel, band, cap
        self.draws[key].append((draw, float(law)))
        names = set(NAMES)
        identical = {}
        for _ in NAMES:
            row = take(records, "policy")
            name, actions = row[1:3]
            require(name in names, "invalid policy order or repeated policy")
            names.remove(name)
            values = scores(row, band)
            require(
                identical.setdefault(actions, values) == values,
                "different scores for the same policy",
            )
            self.data[key][name].append(values)
        return setup

    def load(self, folder, seed_values, verifier):
        for label, seed in seed_values.items():
            first, count = PANELS[label]
            timing = (folder / f"{label}.time.tsv").read_text().splitlines()
            for row, mode in zip(timing, MODES, strict=True):
                name, *durations = row.split()
                require(
                    name == mode
                    and len(durations) == 6
                    and min(map(int, durations)) > 0,
                    "bad clocks",
                )
            h = hashlib.sha256()
            with lzma.open(folder / f"{label}.csv.xz") as src:
                records = csv.reader(lines(src, h, verifier))
                for draw in range(first, first + count):
                    for b in range(4):
                        a, z = (
                            self.case(records, label, draw, b, cap, seed)
                            for cap in CAPS
                        )
                        require(a == z, "mismatched setup observations")
                require(next(records, None) is None, "extra records")
            self.checks.append(f"{h.hexdigest()}  {label}.csv\n")

    def costs(self):
        rows = [
            [
                "band",
                "cap",
                "mode",
                "roots",
                "setup",
                "probes",
                "calls",
                "visits",
                "full",
                "wasted",
                "skills",
                "inside",
                "delayed",
                "switches",
                "direct",
                "later",
                "early",
                "unused",
                "lost_goals",
                "lost_falls",
                "falls",
                "goals",
            ]
        ]
        for (b, cap, mode), (n, *values) in self.cost.items():
            rows.append(
                (BANDS[b], cap, mode, n, 32 if b < 2 else 24, *(x / n for x in values))
            )
        return table(rows)


def choose(data):
    refs = {}
    rows = [
        [
            "task",
            "cap",
            "family",
            "share",
            "dev_return",
            "dev_goal",
            "val_return",
            "val_goal",
            "by_return",
            "by_goal",
        ]
    ]
    for task, pair in TASKS.items():
        for cap in CAPS:
            for family in FAMILIES:
                totals = {
                    share: tuple(
                        fmean(col)
                        for panel in ("development", "validation")
                        for col in zip(
                            *average(data, (panel,), pair, cap, family + share),
                            strict=True,
                        )
                    )
                    for share in FIXED
                }
                winners = []
                for col in (0, 1):
                    ranked = sorted(FIXED, key=lambda x: (-totals[x][col], int(x)))[:2]
                    winners.append(
                        min(ranked, key=lambda x: (-totals[x][col + 2], int(x)))
                    )
                refs[task, cap, family] = tuple(family + w for w in winners)
                for share, v in totals.items():
                    rows.append((task, cap, family, share, *v, *winners))
    return refs, table(rows)


def delta(left, right, k):
    return [a[k] - b[k] for a, b in zip(left, right, strict=True)]


def halves(values):
    return fmean(values[:384]), fmean(values[384:])


def contrasts(data, refs):
    controls = [
        [
            "task",
            "cap",
            "share",
            "selected",
            "delta_return",
            "lo",
            "hi",
            "delta_goal",
            "lo_goal",
            "hi_goal",
            "interaction_return",
            "lower",
            "upper",
            "interaction_goal",
            "goal_lower",
            "goal_upper",
            "panel_veto",
        ]
    ]
    rows = [
        [
            "task",
            "cap",
            "group",
            "reference",
            "n",
            "delta_return",
            "lo",
            "hi",
            "boot_lo",
            "boot_hi",
            "delta_goal",
            "goal_lo",
            "goal_hi",
            "boot_goal_lo",
            "boot_goal_hi",
            "panel1_return",
            "panel2_return",
            "panel1_goal",
            "panel2_goal",
            "tail_delta",
            "tail_lo",
            "tail_hi",
            "severe_ref",
            "severe_new",
            "introduced",
            "upper_if_zero",
            "gate",
        ]
    ]
    for task, pair in TASKS.items():
        for cap in CAPS:
            chosen = refs[task, cap, "joint"][0]
            means = {
                name: average(data, BLIND, pair, cap, name)
                for name in NAMES
                if name.startswith(("first", "joint"))
            }
            for share in (*FIXED, "a"):
                change = [
                    delta(means["jointu"], means["joint" + share], k) for k in (0, 1)
                ]
                interaction = []
                for k in (0, 1):
                    before = delta(means["firstu"], means["first" + share], k)
                    effect = [a - b for a, b in zip(change[k], before, strict=True)]
                    interaction.extend(bounds(effect, 0.05))
                veto = any(min(halves(series)) < 0 for series in change)
                controls.append(
                    (
                        task,
                        cap,
                        share,
                        int(chosen == "joint" + share),
                        *bounds(change[0], 0.05),
                        *bounds(change[1], 0.05),
                        *interaction,
                        int(veto),
                    )
                )
            for ref in ("firstu", chosen):
                for bands in (pair, (pair[0],), (pair[1],)):
                    pooled = len(bands) == 2
                    a = average(data, BLIND, bands, cap, "jointu")
                    b = average(data, BLIND, bands, cap, ref)
                    dr, dg = (delta(a, b, k) for k in (0, 1))
                    panel = (*halves(dr), *halves(dg))
                    alpha = 0.05 / 16 if pooled else 0.05
                    rc, gc = bounds(dr, alpha), bounds(dg, alpha)
                    rb, gb, tb = bootstrap(
                        a, b, alpha, not pooled, 50000 if pooled else 4096
                    )
                    detail = ["NA"] * 7
                    if pooled:
                        gate = min(*panel, rc[1], gc[1], rb[0], gb[0]) > 0
                    else:
                        limit = LIMITS[bands[0] // 2]
                        counts = [sum(x[0] < limit for x in group) for group in (b, a)]
                        introduced = sum(
                            x[0] < limit <= y[0] for x, y in zip(a, b, strict=True)
                        )
                        upper = "NA" if introduced else 1 - 0.05 ** (1 / len(a))
                        dt = tail([x[0] for x in a]) - tail([x[0] for x in b])
                        detail = [dt, *tb, *counts, introduced, upper]
                        gate = (
                            min(*panel, dt) >= 0
                            and tb[0] > -1
                            and not introduced
                            and upper < 0.005
                        )
                    label = "both" if pooled else BANDS[bands[0]]
                    rows.append(
                        (
                            task,
                            cap,
                            label,
                            ref,
                            len(a),
                            *rc,
                            *rb,
                            *gc,
                            *gb,
                            *panel,
                            *detail,
                            int(gate),
                        )
                    )
    return table(rows), table(controls)


def coverage(path):
    groups = defaultdict(lambda: [0.0] * 21)
    with path.open() as src:
        for row in csv.reader(src, delimiter="\t"):
            if row[0] == "band":
                continue
            band, cap, mode, state, *raw = row
            b, s = int(band), int(state)
            hazard = (24 <= s <= 34) if b < 2 else s >= 15
            for group in ("all", "edge") if hazard else ("all",):
                cells = groups[b, cap, mode, group]
                for i, value in enumerate(raw):
                    cells[i] += float(value)
    rows = [
        [
            "band",
            "cap",
            "mode",
            "subset",
            "roots",
            "direct",
            "direct_falls",
            "inside",
            "inside_falls",
            "later",
            "later_falls",
            "tail",
            "tail_falls",
            "skills",
            "skill_falls",
            "first_skill",
            "reuse_skill",
            "first_bias",
            "first_post",
            "reuse_bias",
            "reuse_post",
            "clean_first",
            "clean_reuse",
            "missed_first",
            "missed_reuse",
        ]
    ]
    for (b, cap, mode, scope), x in groups.items():
        n = int(x[0])
        require(
            n
            == 768
            * (
                (37 if scope == "all" else 11)
                if b < 2
                else (18 if scope == "all" else 3)
            ),
            "missing coverage",
        )
        eligible = n if b >= 2 else 768 * 11
        actions = n * (4 if b < 2 else 3)
        rows.append(
            (
                BANDS[b],
                cap,
                mode,
                scope,
                n,
                *(int(v) for v in x[1:11]),
                *(v / eligible for v in x[11:13]),
                *(v / actions for v in x[13:17]),
                *(int(v) for v in x[17:19]),
                *(x[19 + k] / x[17 + k] if x[17 + k] else "NA" for k in (0, 1)),
            )
        )
    return table(rows)


def verify(study, folder, keys, count, work, states):
    replay = work / "replay"
    subprocess.run([*RUST, HERE / "replay.rs", "-o", replay], check=True)
    with (
        states.open("wb") as dest,
        subprocess.Popen(
            [replay, str(count)], stdin=subprocess.PIPE, stdout=dest
        ) as child,
    ):
        try:
            study.load(folder, keys, child.stdin)
        finally:
            child.stdin.close()
        require(child.wait() == 0, "evidence replay failed")
    with forward(True, count) as sink:
        for panel in keys:
            with lzma.open(folder / f"{panel}.csv.xz") as stream:
                for line in stream:
                    if line.startswith((b"case,", b"policy,")):
                        sink.write(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--forward", action="store_true")
    parser.add_argument("--details", type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--selection", action="store_true")
    action.add_argument("--export", type=Path)
    args = parser.parse_args()
    keys = check(args.seeds, "select" if args.selection else "all")
    study = Replay()
    count = sum(PANELS[p][1] for p in keys) * 8 * len(NAMES)
    results = {}
    if args.details:
        args.details.mkdir()
    if args.forward:
        with TemporaryDirectory() as work:
            states = (args.details or Path(work)) / "states.tsv"
            verify(study, args.records, keys, count, Path(work), states)
            if not args.selection:
                results["coverage.tsv"] = coverage(states)
    else:
        study.load(args.records, keys, None)
    refs, choices = choose(study.data)
    if args.selection:
        print(choices, end="")
        return
    require(choices == (HERE / "selection.tsv").read_text(), "selection changed")
    require(
        digest(HERE / "selection.tsv")
        == (HERE / "selection.sha256").read_text().split()[0],
        "selection digest",
    )
    matrix = study.matrix(refs, NAMES, FAMILIES, LIMITS)
    if args.details:
        (args.details / "panels.tsv").write_text(matrix)
    results["matrix.tsv"] = "".join(
        x
        for x in matrix.splitlines(keepends=True)
        if x.startswith(("panel\t", "both\t"))
    )
    results["costs.tsv"] = study.costs()
    results["records.sha256"] = "".join(study.checks)
    if not args.export:
        require(
            results["records.sha256"] == (HERE / "records.sha256").read_text(),
            "record digest",
        )
    results["primary.tsv"], results["interaction.tsv"] = contrasts(study.data, refs)
    if args.export:
        args.export.mkdir()
    for name, content in results.items():
        if args.export:
            (args.export / name).write_text(content)
        else:
            require(content == (HERE / name).read_text(), f"changed report in {name}")
    checks = (
        " with independent policy and score replay"
        if args.forward
        else " and cost ledgers"
    )
    print(f"Verified {count} reuse records{checks}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"reuse review failed: {error}")
