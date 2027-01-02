# usage: python3 -BS check.py --records DIR [--details DIR]
"""Verify all paired records, reconstruct policies, and recompute forward returns."""

import argparse
import csv
import hashlib
import lzma
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE), str(BASE / "reuse")]

from audit import Replay, extended
from design import BANDS, BLIND, CAPS, table
from outcomes import LIMITS, contrasts, decision, select
from review import forward, level, require, scores, take
from runner import HERE, MODES, NAMES, PANELS, PRIOR, RUST, digest, keys


def prefix_row(text, band, state, cap, mode):
    ledger, trace = text.rsplit(":", 1)
    trace = trace.partition("|")[0]
    m = "u" if mode in ("max", "p", "g") else mode
    values = extended(ledger, band, state, cap, m)
    probes, calls, _, _, _, skills, duration, late, switches = values[:9]
    eligible = band >= 2 or 24 <= state < 35
    longest = (18 - state if band >= 2 else 35 - state) if eligible else 0
    if mode == "max":
        k = 3 if band >= 2 else 4
        next_cost = longest if probes % (k + int(eligible)) == k else 1
        require(
            calls + 24 <= cap < calls + next_cost + 24 and switches == 1,
            "maximum split",
        )
    require(bool(trace) == (eligible and mode in ("p", "g")), "prefix eligibility")
    cost = hits = delayed = 0
    for char in trace:
        digit = int(char, 36)
        steps = 1 + digit % 18
        require(cost < cap // 4 and steps <= longest, "probe after crossing")
        hits += digit >= 18
        delayed += digit >= 18 and steps > 1
        cost += steps
    if trace:
        require(
            cap // 4 <= cost <= min(calls, duration) and cost + 24 <= cap, "prefix cost"
        )
        require(len(trace) <= min(probes, skills) and delayed <= late, "skill exposure")
    if mode == "p":
        require(
            len(trace) == probes and cost == calls and switches == int(eligible),
            "prefix-only",
        )
    return values, (int(eligible), len(trace), cost, hits, delayed)


class Paired(Replay):
    def __init__(self):
        super().__init__()
        self.prefix = defaultdict(lambda: [0] * 5)
        self.timing = defaultdict(lambda: [0] * 5)
        self.states = defaultdict(lambda: [0] * 23)

    def case(self, records, panel, draw, band, cap, seed):
        _, _, _, _, law, paid = take(records, "case", draw, band, cap)
        n = 37 if band < 2 else 18
        require(
            float(law) == level(seed, draw, band)
            and int(paid) == (1184 if n == 37 else 432),
            "setup",
        )
        if cap == CAPS[0]:
            require(law not in self.seen, "repeated law")
            self.seen.add(law)
        _, setup = take(records, "setup")
        costs = {}
        for mode in MODES:
            tokens = take(records, "calls", mode)[2:]
            require(len(tokens) == n, "missing roots")
            costs[mode] = tokens
            for s, token in enumerate(tokens):
                work, prefix = prefix_row(token, band, s, cap, mode)
                ordered = token.partition("|")[2]
                require(
                    len(ordered)
                    == (4 * (work[0] + work[2]) if mode in ("u", "g") else 0),
                    "ordered samples",
                )
                if mode in ("p", "g") and not prefix[0]:
                    original = "u" if mode == "g" else "0"
                    require(token == costs[original][s], "ineligible root changed")
                if panel in BLIND:
                    key = band, cap, mode
                    totals = self.cost[key]
                    totals[0] += 1
                    for j, value in enumerate(work, 1):
                        totals[j] += value
                    for j, value in enumerate(prefix):
                        self.prefix[key][j] += value
                    state = self.states[BANDS[band], cap, mode, s]
                    for j, value in enumerate((1, *work, *prefix)):
                        state[j] += value
            require(len(take(records, "evidence", mode)) == 6, "incomplete evidence")
        key = panel, band, cap
        self.draws[key].append((draw, float(law)))
        policies = {}
        for mode in NAMES:
            row = take(records, "policy", mode)
            data = scores(row, band)
            require(
                policies.setdefault(row[2], data) == data, "inconsistent policy scores"
            )
            self.data[key][mode].append(data)
        return setup

    def load(self, folder, seeds, hist, verifier, panels=PANELS):
        for panel, seed in seeds.items():
            start, count = panels[panel]
            timing = (folder / f"{panel}.time.tsv").read_text().splitlines()
            for row, mode in zip(timing, MODES, strict=True):
                name, *times = row.split()
                collection, prefix, trace, fit, suffix = values = list(map(int, times))
                require(
                    name == mode
                    and 0 <= prefix < collection - trace
                    and min(trace, fit, suffix) > 0,
                    "timing",
                )
                require(bool(prefix) == (mode in ("p", "g")), "prefix times")
                if panel in BLIND:
                    for j, x in enumerate(values):
                        self.timing[mode][j] += x
            checksum = hashlib.sha256()
            with lzma.open(folder / f"{panel}.csv.xz") as source:
                records = csv.reader(stream(source, checksum, hist, verifier))
                for draw in range(start, start + count):
                    for b in range(4):
                        a, z = (
                            self.case(records, panel, draw, b, cap, seed)
                            for cap in CAPS
                        )
                        require(a == z, "mismatched calibration")
                require(next(records, None) is None, "extra records")
            self.checks.append(f"{checksum.hexdigest()}  {panel}.csv\n")

    def costs(self):
        rows = [line.split("\t") for line in super().costs().splitlines()]
        rows[0].extend(
            (
                "probe_share",
                "tail_share",
                "eligible",
                "prefix_n",
                "prefix_calls",
                "prefix_hits",
                "prefix_late",
            )
        )
        for row in rows[1:]:
            key = (BANDS.index(row[0]), int(row[1]), row[2])
            n, _, calls, _, _, waste = self.cost[key][:6]
            total = n * key[1]
            row.extend((calls / total, waste / total, *self.prefix[key]))
        return table(rows)


def stream(source, checksum, hist, verifier):
    for line in source:
        checksum.update(line)
        hist.write(line)
        if line.startswith((b"case,", b"policy,")):
            verifier.write(line)
        yield line.decode("ascii")


def verify(study, folder, seeds, work, panels=PANELS):
    count = sum(panels[p][1] for p in seeds) * 8 * len(NAMES)
    code = (PRIOR / "replay.rs").read_text().split("#[derive(Default)]")[0]
    (work / "histograms.rs").write_text(code[code.index("use std::") :])
    shutil.copyfile(HERE / "verify.rs", work / "verify.rs")
    shutil.copyfile(HERE / "order.rs", work / "order.rs")
    binary = work / "verify"
    subprocess.run([*RUST, work / "verify.rs", "-o", binary], check=True)
    with (
        forward(True, count) as scoring,
        subprocess.Popen([binary, str(count)], stdin=subprocess.PIPE) as replay,
    ):
        try:
            study.load(folder, seeds, replay.stdin, scoring, panels)
        finally:
            replay.stdin.close()
        require(replay.wait() == 0, "decision replay failed")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--selection", action="store_true")
    action.add_argument("--export", type=Path)
    parser.add_argument("--details", type=Path)
    args = parser.parse_args()
    seeds = keys(args.seeds, "select" if args.selection else "all")
    study = Paired()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        count = verify(study, args.records, seeds, work)
        refs, choices = select(study.data)
        if args.selection:
            print(choices, end="")
            return
        require(choices == (HERE / "selection.tsv").read_text(), "selection changed")
        require(
            digest(HERE / "selection.tsv")
            == (HERE / "selection.sha256").read_text().split()[0],
            "selection digest",
        )
        matrix = study.matrix(refs, NAMES, ("local",), LIMITS)
        matrix = matrix.replace(
            "goal_reference\tdelta_vs_goal", "risk_reference\tdelta_goal_vs_risk"
        )
        if args.details:
            args.details.mkdir()
            (args.details / "panels.tsv").write_text(matrix)
            fields = study.costs().splitlines()[0].split("\t")
            header = [*fields[:3], "state", "roots", *fields[5:22], *fields[-5:]]
            totals = [[*key, *counts] for key, counts in study.states.items()]
            (args.details / "state-totals.tsv").write_text(table([header, *totals]))
        results = {
            "matrix.tsv": "".join(
                x
                for x in matrix.splitlines(keepends=True)
                if x.startswith(("panel\t", "both\t"))
            ),
            "costs.tsv": study.costs(),
            "records.sha256": "".join(study.checks),
        }
        if not args.export:
            require(
                results["records.sha256"] == (HERE / "records.sha256").read_text(),
                "record digest",
            )
        resample = work / "resample"
        subprocess.run([*RUST, HERE / "resample.rs", "-o", resample], check=True)
        results["primary.tsv"] = contrasts(study, refs, resample)
        results["decision.tsv"] = decision(results["primary.tsv"])
    if args.export:
        args.export.mkdir()
    for name, content in results.items():
        if args.export:
            (args.export / name).write_text(content)
        else:
            require(content == (HERE / name).read_text(), f"changed {name}")
    print(f"Verified {count} policies, paid calls, and forward evaluations.")
    print(
        "Blind seconds for sampling, its prefix, trace encoding, fitting, and the suffix check."
    )
    for mode, elapsed in study.timing.items():
        print(mode, *(f"{x / 1e9:.6f}" for x in elapsed))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"minimum probe review failed: {error}")
