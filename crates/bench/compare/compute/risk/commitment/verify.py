# usage: python3 -BS verify.py --records DIR
"""Replay the two caps, count executed decisions, and recompute all paired results."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "suffix"))

import confirm
from check import forward, level, prefix_row, require, scores, stream, take
from design import BANDS, table
from results import summarize
from trial import CAPS, HERE, PANELS, POLICIES, RUST, edit, keys


def verifier(work):
    path = confirm.verifier(work)
    shutil.copyfile(HERE / "synthetic.rs", work / "synthetic.rs")
    edit(
        work / "reconstruct.rs",
        (
            ("direct: &Model)", "direct: &Model, cap: usize)"),
            ('"75" => 72', '"75" => 3 * cap / 4'),
            ("remaining = 96", "remaining = cap"),
            ("waste = 96", "waste = cap"),
        ),
    )
    edit(
        path,
        (
            ("mod order;", "mod order;\nmod synthetic;"),
            ("+ row[4] == 96", "+ row[4] == cap"),
            ("&calls[s], &h[0]);", "&calls[s], &h[0], cap);"),
            (
                "let [_, joint] = decide(&setup, &merge(&h, &[1, 2]));",
                """let mut steps = merge(&h, &[1, 2]);
                for menu in steps.chunks_mut(5) { menu[3].clear(); }
                let [_, joint] = decide(&setup, &steps);
                synthetic::check(&setup, &steps, &joint);
                assert!(expected.insert("Force", joint.replace('1', "3")).is_none());""",
            ),
            ("mode.to_owned(), joint", '"Primitive", joint'),
            (
                'assert!(expected.insert(format!("s{mode}"), tail).is_none());',
                """assert!(expected.insert("Interrupt", tail.replace('3', "1")).is_none());
                assert!(expected.insert("Suffix", tail).is_none());""",
            ),
        ),
    )
    return path


def execution(actions, hazard, x):
    """Count decisions offline, exploiting that fast skills can only advance or fall."""
    require(len(actions) == 18 and set(actions) <= set("0123"), "invalid Bridge policy")
    falls = x[2] + x[3]
    steps = -x[0] - 99 * falls
    if "3" not in actions:
        return (steps, 0, 0, 0, falls, 0, 0)
    first = actions.index("3")
    live = [1.0] + [0.0] * 17
    lookups = inside = starts = solo = initial = late = 0.0
    for _ in range(64):
        future = [0.0] * 19
        for s, mass in enumerate(live):
            if not mass:
                continue
            if s > first:
                inside += mass
            else:
                lookups += mass
                if s == first:
                    starts += mass
            action = "1" if s >= first else actions[s]
            if action == "0":
                future[s] += mass * (2 / 3)
                future[s + 1] += mass / 3
            elif action == "2":
                future[s] += mass
            else:
                lost = mass * hazard if s >= 15 else 0.0
                future[0] += lost
                future[s + 1] += mass - lost
                if s < first:
                    solo += lost
                elif s == first:
                    initial += lost
                else:
                    late += lost
        live = future[:18]
    require(
        abs(steps - lookups - inside) < 1e-8
        and abs(falls - solo - initial - late) < 1e-8
        and abs(x[1] + sum(live) - 1) < 1e-8,
        "unbalanced execution",
    )
    return (lookups, inside, starts, int(starts > 0), solo, initial, late)


def read_case(rows, panel, seed, draw, band, cap, setup, spent):
    _, _, _, _, law, fee = take(rows, "case", draw, band, cap)
    p = level(seed, draw, band)
    require(float(law) == p and fee == "432", "case")
    _, h = take(rows, "setup")
    require(h and setup in (None, h), "calibration changed")
    calls = take(rows, "calls", 75)[2:]
    require(len(calls) == 18, "missing root")
    for s, token in enumerate(calls):
        ledger, _ = prefix_row(token, band, s, cap, "75")
        cost = spent[band, cap]
        for j, k in enumerate((1, 3, 4, 13, 14)):
            cost[j] += ledger[k]
    require(len(take(rows, "evidence", 75)) == 7, "evidence")
    views = {}
    for name in POLICIES:
        row = take(rows, "policy", name)
        x = scores(row, band)
        views[name] = (*x, *execution(row[2], p, x))
    return h, (panel, draw, p, views)


def timings(folder, panel):
    rows = (folder / f"{panel}.time.tsv").read_text().splitlines()
    cells = [(b, c) for b in (2, 3) for c in CAPS]
    for (band, cap), row in zip(cells, rows, strict=True):
        b, c, total, prefix, log, fit, suffix = map(int, row.split())
        # The collection timer includes logging. Both fit timers run afterward.
        require(
            (band, cap) == (b, c)
            and total > log >= 0
            and prefix == 0
            and min(fit, suffix) > 0,
            "timing",
        )
        yield panel, BANDS[band], cap, total, log, fit, suffix


def replay(folder, work, seeds, panels=PANELS):
    binary = work / "verify"
    subprocess.run([*RUST, verifier(work), "-o", binary], check=True)
    count = sum(panels[p][1] for p in seeds) * 4 * len(POLICIES)
    records = defaultdict(list)
    spent = defaultdict(lambda: [0] * 5)
    checks = []
    elapsed = [
        ["panel", "band", "cap", "collect_ns", "log_ns", "primitive_ns", "suffix_ns"]
    ]
    with (
        forward(True, count) as scoring,
        subprocess.Popen([binary, str(count)], stdin=subprocess.PIPE) as checks_proc,
    ):
        try:
            for panel, seed in seeds.items():
                start, n = panels[panel]
                elapsed.extend(timings(folder, panel))
                checksum = hashlib.sha256()
                with lzma.open(folder / f"{panel}.csv.xz") as src:
                    rows = csv.reader(stream(src, checksum, checks_proc.stdin, scoring))
                    for draw in range(start, start + n):
                        for band in (2, 3):
                            setup = None
                            for cap in CAPS:
                                setup, case = read_case(
                                    rows, panel, seed, draw, band, cap, setup, spent
                                )
                                records[band, cap].append(case)
                    require(next(rows, None) is None, "extra records")
                checks.append(f"{checksum.hexdigest()}  {panel}.csv\n")
        finally:
            checks_proc.stdin.close()
        require(checks_proc.wait() == 0, "replay failed")
    costs = [
        [
            "band",
            "cap",
            "draws",
            "setup",
            "probe",
            "full",
            "tail",
            "lost_goals",
            "lost_falls",
            "share",
        ]
    ]
    for (band, cap), amounts in sorted(spent.items()):
        n = len(records[band, cap])
        require(sum(amounts[:3]) == 18 * n * cap, "budget")
        costs.append(
            (BANDS[band], cap, n, 432 * n, *amounts, amounts[0] / (18 * n * cap))
        )
    return records, {
        "records.sha256": "".join(checks),
        "costs.tsv": table(costs),
        "timings.tsv": table(elapsed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--export", type=Path)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="allow new runtimes for a fresh collection",
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        data, files = replay(args.records, work, keys(args.seeds))
        files.update(summarize(data, work))
        for name, contents in files.items():
            if args.export:
                args.export.mkdir(parents=True, exist_ok=True)
                with (args.export / name).open("x") as output:
                    output.write(contents)
            elif not (args.repeat and name == "timings.tsv"):
                require(contents == (HERE / name).read_text(), f"changed {name}")
    print("Verified 98,304 paired policy tables, costs, and decision checks.")
