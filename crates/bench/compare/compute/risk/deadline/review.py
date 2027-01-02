"""Collect isolated stages or verify a complete archive using only its paired inputs."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import allocation, check_score, decision, history, tapes
from build import (
    BLIND,
    CAPS,
    HERE,
    NAMES,
    SELECT,
    H,
    archive,
    compile_trial,
    digest,
    inventory,
    require,
    seeds,
    table,
    write,
)
from results import Analysis, Means, Tuning, choose, compact

LEDGER = [
    "phase",
    "tasks",
    "potential_ticks",
    "bank_ns",
    "analysis_ns",
    "stream_sha256",
]
CLOCKS = [
    "models",
    "solves",
    "route_ns",
    "free_ns",
    "price_ns",
    "refresh_ns",
    "finish_ns",
]
COLUMNS = LEDGER + [f"{name}_{cap}" for cap in CAPS for name in CLOCKS]


def read_task(read, bank, i, width, picks, prior, counts):
    require(read() == [b"T", str(i).encode()], "task index")
    family = i // width % 2
    literal = {}
    for h in H:
        masks = (picks[family, h, 0, "Literal"],) if picks else range(32)
        for mask in masks:
            row = read()
            require(
                row[0] == b"L" and tuple(map(int, row[1:3])) == (h, mask),
                "literal order",
            )
            score = tuple(map(float, row[3:]))
            check_score(score, h)
            literal[h, mask] = score
    bills = {}
    fits = {}
    for slot, cap in enumerate(CAPS):
        for k in range(7 if cap else 1):
            deadlines = [
                h
                for h in H
                if not picks or any(picks[family, h, cap, name] == k for name in NAMES)
            ]
            if not deadlines:
                continue
            row = read()
            require(
                row[0] == b"P"
                and tuple(map(int, row[1:3])) == (cap, k)
                and len(row) == 10,
                "payment label",
            )
            bill, m = allocation(bank, prior, row)
            bills[cap, k] = bill
            for h in deadlines:
                line = read()
                fit = decision(line, bank, family == 1, m, i % 257 == 0)
                require(int(line[1]) == h, "clock order")
                fits[h, cap, k] = fit
                counts[slot][0] += 1
                counts[slot][1] += fit.solves
    return bills, literal, fits


def process(exe, root, phase, banks, prior, source, analysis, picks, usage, audit):
    width = 4 if phase in BLIND else 3
    n = (SELECT | BLIND)[phase]
    cmd = [
        exe,
        "audit" if audit else "run",
        str(width),
        str(n),
        root / "history.bin",
        root / f"{phase}.bin",
        compact(picks),
    ]
    stream = hashlib.sha256()
    counts = [[0, 0] for _ in CAPS]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as job:

        def read():
            line = job.stdout.readline()
            require(line, "short evidence stream")
            stream.update(line)
            return line.split()

        require(read() == [b"H", str(source).encode()], "history charge")
        for i, bank in enumerate(banks):
            bills, literal, fits = read_task(read, bank, i, width, picks, prior, counts)
            for (cap, k), bill in bills.items():
                usage.add((phase, cap, k), bill[1:])
            analysis.add(phase, i, bills, literal, fits)
        require(job.stdout.read() == b"", "unexpected tasks")
        stderr = job.stderr.read().decode()
        require(job.wait() == 0, stderr)
        clocks = [list(map(int, line.split())) for line in stderr.splitlines()]
    for observed, expected in zip(clocks, counts, strict=True):
        require(
            len(observed) == len(CLOCKS) and observed[:2] == expected,
            "clock accounting",
        )
    return stream.hexdigest(), clocks


class Run:
    def __init__(self, opts, exe):
        self.root = opts.records
        self.phase = opts.phase
        self.exe = exe
        self.keys = seeds(
            opts.seeds, SELECT if opts.phase == "select" else SELECT | BLIND
        )
        self.clocks = [["phase", "budget", *CLOCKS]]
        self.charges = [[*LEDGER[:-1], "paid_ticks", "literal_scores", "models"]]
        self.usage = Means()
        self.ticks = 0
        self.prior = []
        self.history = []

    def panel(self, name, n, analysis, picks, expected):
        raw = self.root / f"{name}.bin"
        width = 4 if name in BLIND else 3
        count = n * width * 2
        before = perf_counter_ns()
        if not expected:
            cmd = [self.exe, "bank", str(width), str(n), str(self.keys[name]), raw]
            expanded = int(subprocess.check_output(cmd))
        generation = perf_counter_ns() - before
        banks = list(tapes(raw.read_bytes(), width, count))
        billed = sum(b.ticks for b in banks)
        if not expected:
            require(expanded == billed, "raw tick sum")
        start = perf_counter_ns()
        if name == "history":
            self.ticks, self.prior, self.history = history(banks)
            signature = digest(table(self.history).encode())
            clocks = [[0] * len(CLOCKS) for _ in CAPS]
        else:
            signature, clocks = process(
                self.exe,
                self.root,
                name,
                banks,
                self.prior,
                self.ticks,
                analysis,
                picks,
                self.usage,
                bool(expected),
            )
        elapsed = perf_counter_ns() - start
        data = [
            name,
            count,
            billed,
            generation,
            elapsed,
            signature,
            *[x for row in clocks for x in row],
        ]
        if expected:
            require(
                len(expected) == len(COLUMNS) and expected[0] == name,
                "panel provenance",
            )
            registered = [x if i in (0, 5) else int(x) for i, x in enumerate(expected)]
            require(
                registered[:3] == data[:3] and registered[5] == signature,
                "stream signature",
            )
            require(min(registered[3:5]) > 0, "phase time")
            for i, c in enumerate(clocks):
                begin = 6 + i * len(CLOCKS)
                recorded = registered[begin : begin + len(CLOCKS)]
                require(
                    recorded[:2] == c[:2] and (not c[0] or min(recorded[2:]) > 0),
                    "paid fits",
                )
                clocks[i] = recorded
            data = registered
        for cap, c in zip(CAPS, clocks, strict=True):
            if name != "history":
                self.clocks.append([name, cap, *c])
        actual = (
            self.ticks
            if name == "history"
            else sum(row[0] for key, row in self.usage.values.items() if key[0] == name)
        )
        literal = 0 if name == "history" else count * len(H) * (1 if picks else 32)
        self.charges.append(
            [*data[:5], int(actual), literal, sum(x[0] for x in clocks)]
        )
        print(f"{name} {count} paired tasks checked", file=sys.stderr, flush=True)
        return data

    def stage(self, phases, file, analyses, picks):
        path = self.root / file
        replay = self.phase == "review" or (self.phase == "blind" and phases == SELECT)
        if replay:
            original = path.read_text().splitlines()
            require(
                original[0].split() == COLUMNS and len(original) == 1 + len(phases),
                "stage signature",
            )
            expected = [x.split() for x in original[1:]]
            require(all(expected), "empty stage")
        else:
            expected = [None] * len(phases)
        lines = [COLUMNS]
        for (name, n), analysis, old in zip(
            phases.items(), analyses, expected, strict=True
        ):
            lines.append(self.panel(name, n, analysis, picks, old))
        if not replay:
            write(path, table(lines))

    def summarize(self):
        names = [
            "phase",
            "budget",
            "schedule",
            "fits",
            "calls",
            "calibration",
            "express",
            "commands",
            "discarded",
            "censored",
            "complete_drops",
            *[f"row{j}" for j in range(10)],
        ]
        return {
            "history.tsv": table(self.history),
            "usage.tsv": self.usage.report(names),
            "clocks.tsv": table(self.clocks),
            "generation.tsv": table(self.charges),
        }


def verify(body, lock):
    require(body == lock.read_text(), "selection disagreement")
    require(
        (lock.parent / "selection.sha256").read_text()
        == f"{digest(body.encode())}  selection.tsv\n",
        "unlocked selection",
    )


def run(opts, tmp):
    root = opts.records
    source = (HERE / "source.sha256").read_text()
    require(source == inventory(), "source mismatch")
    if opts.phase == "review":
        require(
            archive(root) == (HERE / "records.sha256").read_text(), "archive mismatch"
        )
    elif opts.phase == "blind":
        names = {f"{k}.bin" for k in SELECT} | {"preparation.tsv"}
        require(
            {p.name for p in root.iterdir()} == names
            and all(not p.is_symlink() for p in root.iterdir()),
            "expect only selection inputs",
        )
    else:
        root.mkdir(exist_ok=True, parents=True)
        require(not any(root.iterdir()), "new records directory required")
    if opts.phase in ("select", "blind"):
        require(opts.export is not None, "export required")
        opts.export.mkdir(exist_ok=True, parents=True)
        require(not any(opts.export.iterdir()), "empty export required")
    trial = Run(opts, compile_trial(tmp))
    dev, valid = Tuning(), Tuning()
    trial.stage(SELECT, "preparation.tsv", [None, dev, valid], {})
    picks, body = choose(dev, valid)
    if opts.phase == "select":
        write(opts.export / "selection.tsv", body)
        write(
            opts.export / "selection.sha256",
            f"{digest(body.encode())}  selection.tsv\n",
        )
        require(source == inventory(), "source changed")
        return
    verify(body, HERE / "selection.tsv")
    failures = {c: dev.failures[c] + valid.failures[c] for c in CAPS}
    report = Analysis(picks, failures)
    trial.stage(BLIND, "evaluation.tsv", [report, report], picks)
    output = report.summarize() | trial.summarize()
    output["records.sha256"] = archive(root)
    require(source == inventory(), "source changed")
    for name, data in output.items():
        if opts.phase == "blind":
            write(opts.export / name, data)
        elif opts.phase == "repeat" and name in (
            "clocks.tsv",
            "generation.tsv",
            "records.sha256",
        ):
            if name == "records.sha256":
                require(
                    all(
                        row in (HERE / name).read_text().splitlines()
                        for row in data.splitlines()
                        if row.endswith(".bin")
                    ),
                    "bank digest",
                )
            else:

                def counts(text, name=name):
                    return [
                        row.split()[: 4 if name == "clocks.tsv" else 3]
                        for row in text.splitlines()
                    ]

                require(
                    counts(data) == counts((HERE / "tables" / name).read_text()),
                    "resource count",
                )
        else:
            require(
                data
                == (
                    HERE / name if name == "records.sha256" else HERE / "tables" / name
                ).read_text(),
                f"different {name}",
            )
    print(
        "Verified all payments, locked controls, endpoint policies, tail metrics, and gates."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument(
        "--phase", choices=("select", "blind", "review", "repeat"), default="review"
    )
    cli.add_argument("--export", type=Path)
    cli.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    with TemporaryDirectory() as folder:
        run(cli.parse_args(), Path(folder))
