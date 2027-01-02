"""Collect and replay new observations with the previous fixed-budget Bridge code."""

import csv
import hashlib
import lzma
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
RISK = HERE.parent
PREV = RISK / "commitment"
sys.path[:0] = [str(PREV), str(PREV / "dispatch")]

import verify
from check import forward, level, prefix_row, require, scores, take
from design import table
from trial import CAPS, POLICIES, ROOT, RUST, assemble, digest, edit, runner

SELECT = {"development": (32000, 96), "validation": (33000, 96)}
BLIND = {"blind1": (36000, 9216), "blind2": (45500, 9216)}
BANDS = {2: "rare", 3: "delayed", 4: "middle"}
GRID = tuple(f"{k}{i}" for k in "GL" for i in range(7))


def keys(path, required):
    hashes = dict(
        x.split() for x in (HERE / "commitments.tsv").read_text().splitlines()
    )
    high = {
        int(row.split()[1]) >> 18
        for root in (RISK, RISK / "reuse", RISK / "minimum", RISK / "suffix", PREV)
        for row in (root / "seeds.tsv").read_text().splitlines()
    }
    seeds = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        name, n = raw.decode().split()
        seed = int(n)
        require(
            name not in seeds and hashlib.sha256(raw).hexdigest() == hashes.get(name),
            "seed commitment",
        )
        require(0 <= seed < 2**64 and seed >> 18 not in high, "overlapping seeds")
        high.add(seed >> 18)
        seeds[name] = seed
    require(set(required) <= seeds.keys(), "missing seed")
    return seeds


def inventory():
    lines = (HERE / "source.sha256").read_text().splitlines()
    for line in lines:
        expected, file = line.split("  ")
        require(digest(ROOT / file) == expected, f"changed source {file}")
    require(
        len(lines) > 50 and any(x.endswith("/execution/protocol.md") for x in lines),
        "missing source hashes",
    )


def source(work):
    path = assemble(work)
    shutil.copyfile(HERE / "release.rs", path.parent / "release.rs")
    edit(
        work / "task.rs",
        (
            (
                "3 => (Task::Bridge, 0.12, 0.45),",
                "3 => (Task::Bridge, 0.12, 0.45),\n            4 => (Task::Bridge, 0.02, 0.12),",
            ),
        ),
    )
    edit(
        path,
        (
            ("mod routes;", "mod routes;\nmod release;"),
            ("[Clock; 4]", "[Clock; 6]"),
            ("[Clock::default(); 4]", "[Clock::default(); 6]"),
            ("views: [Duration; 2]", "views: [Duration; 4]"),
            ("for band in 2..4 {", "for band in 2..if id >= 36000 { 5 } else { 4 } {"),
            (
                "let label = format!",
                "if t.collect.is_zero() {continue;} let label = format!",
            ),
            (
                'write!(out, "calls,{label}")?;',
                """let timer = Instant::now();
            release::add(&mut policies, &hist[0], id>=36000, cap);
            clock.views[2] += timer.elapsed();
            write!(out, "calls,{label}")?;""",
            ),
            (
                "for value in score::evaluate(&law, &actions) {",
                """let timer = Instant::now();
            let values = score::evaluate(&law, &actions);
            clocks[2 * (band - 2) + cap / 96 - 1].views[3] += timer.elapsed();
            for value in values {""",
            ),
        ),
    )
    return path


def build(work):
    library, binary = work / "libarbolearn.rlib", work / "collect"
    subprocess.run(
        [
            *RUST,
            "--cfg",
            'feature="search"',
            "--crate-type=lib",
            "--crate-name=arbolearn",
            ROOT / "src/lib.rs",
            "-o",
            library,
        ],
        check=True,
    )
    subprocess.run(
        [*RUST, "--extern", f"arbolearn={library}", source(work), "-o", binary],
        check=True,
    )
    return binary


def collect(binary, folder, seeds, panels, choices=None):
    original = os.environ.get("BRIDGE_CHOICES")
    if choices is not None:
        os.environ["BRIDGE_CHOICES"] = ",".join(
            str(choices[cap, k]) for cap in CAPS for k in "GL"
        )
    try:
        runner.collect(binary, folder, {p: seeds[p] for p in panels}, panels)
    finally:
        if original is None:
            os.environ.pop("BRIDGE_CHOICES", None)
        else:
            os.environ["BRIDGE_CHOICES"] = original


def desired(suffix, code, falls, n):
    limit = int(code[1])
    if code[0] == "G":
        threshold = (0, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)[limit]
        stop = limit != 6 and (not n or not limit or falls / n > threshold)
        return suffix.replace("3", "1") if stop else suffix
    return "".join(
        "1" if a == "3" and 18 - s > limit * 3 else a for s, a in enumerate(suffix)
    )


def candidates(choices, cap):
    return GRID if choices is None else tuple(f"{k}{choices[cap, k]}" for k in "GL")


def routed(src, h, oracle, replay):
    for row in src:
        h.update(row)
        if row.startswith((b"policy,", b"case,")):
            oracle.write(row)
        if not row.startswith((b"policy,G", b"policy,L")):
            replay.write(row)
        yield row.decode("ascii")


def hazard(seed, draw, band):
    if band != 4:
        return level(seed, draw, band)
    u = level(seed ^ (4 * draw + 4) ^ (4 * draw + 2), draw, 2)
    return 0.02 + 0.10 * ((u - 0.002) / 0.018)


def pair(rows, draw, band, seed, choices, cost):
    old = None
    for cap in CAPS:
        *_, law, fee = take(rows, "case", draw, band, cap)
        require(
            abs(float(law) - hazard(seed, draw, band)) < 1e-14 and fee == "432",
            "wrong law or setup",
        )
        _, setup = take(rows, "setup")
        require(setup and old in (None, setup), "changed calibration")
        old = setup
        calls = take(rows, "calls", 75)[2:]
        require(len(calls) == 18, "missing root")
        launches = 0
        for s, token in enumerate(calls):
            row, _ = prefix_row(token, band, s, cap, "75")
            launches += row[5]
            for j, k in enumerate((1, 3, 4, 13, 14)):
                cost[band, cap][j] += row[k]
        *_, path = take(rows, "evidence", 75)
        complete = path.removesuffix("/").split("/") if path else []
        lost = sum(x.endswith("1") for x in complete)
        require(len(complete) == launches, "skill starts")
        cost[band, cap][5] += launches
        cost[band, cap][6] += lost
        views = {}
        for code in (*POLICIES, *candidates(choices, cap)):
            item = take(rows, "policy", code)
            if code not in POLICIES:
                require(
                    desired(views["Suffix"][0], code, lost, launches) == item[2],
                    "changed choice",
                )
            views[code] = (item[2], scores(item, band))
        yield cap, (draw, float(law), views, lost, launches)


def replay(folder, work, panels, seeds, choices=None):
    bands = (2, 3) if choices is None else tuple(BANDS)
    n = sum(size for _, size in panels.values()) * len(bands) * 2
    check = work / "check"
    if not check.exists():
        subprocess.run([*RUST, verify.verifier(work), "-o", check], check=True)
    data = defaultdict(list)
    receipt = []
    with (
        forward(True, n * (18 if choices is None else 6)) as oracle,
        subprocess.Popen([check, str(4 * n)], stdin=subprocess.PIPE) as child,
    ):
        try:
            for panel, (start, size) in panels.items():
                h = hashlib.sha256()
                spent = defaultdict(lambda: [0] * 7)
                with lzma.open(folder / f"{panel}.csv.xz") as src:
                    rows = csv.reader(routed(src, h, oracle, child.stdin))
                    for draw in range(start, start + size):
                        for band in bands:
                            for cap, case in pair(
                                rows, draw, band, seeds[panel], choices, spent
                            ):
                                data[panel, band, cap].append(case)
                    require(next(rows, None) is None, "extra rows")
                timers = (folder / f"{panel}.time.tsv").read_text().splitlines()
                for key, row in zip(sorted(spent), timers, strict=True):
                    b, c, total, prefix, log, fit, suffix, rules, score = map(
                        int, row.split()
                    )
                    require(
                        (b, c) == key
                        and total > log >= 0
                        and prefix == 0
                        and min(fit, suffix, rules, score) > 0,
                        "timing",
                    )
                    require(sum(spent[key][:3]) == size * 18 * c, "budget")
                    receipt.append(
                        [
                            panel,
                            BANDS[b],
                            c,
                            size,
                            432 * size,
                            *spent[key],
                            total,
                            log,
                            fit,
                            suffix,
                            rules,
                            score,
                            h.hexdigest(),
                        ]
                    )
        finally:
            child.stdin.close()
        require(child.wait() == 0, "fit replay failed")
    return data, receipt


def select(data):
    out = [["budget", "method", "development", "shortlist", "validation", "winner"]]
    choices = {}
    for cap in CAPS:
        for k in "GL":

            def means(panel, cap=cap, k=k):
                return [
                    fmean(
                        r[2][k + str(i)][1][0]
                        for band in (2, 3)
                        for r in data[panel, band, cap]
                    )
                    for i in range(7)
                ]

            a, b = map(means, SELECT)
            short = sorted(range(7), key=lambda i: -a[i])[:3]
            winner = min(short, key=lambda i: (-b[i], i))
            choices[cap, k] = winner
            for i in range(7):
                out.append(
                    [cap, k + str(i), a[i], int(i in short), b[i], int(i == winner)]
                )
    return choices, table(out)
