# usage: python3 -BS confirm.py --records DIR
"""Reconstruct skill paths, both fitted policies, and all forward outcomes."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "minimum"))

from analysis import analyze, choose
from check import Paired, forward, level, prefix_row, require, scores, stream, take
from design import BANDS, BLIND, table
from sample_paths import BASE, HERE, MODES, NAMES, PANELS, RUST, digest, edit, keys


def evidence(text):
    """Count directly clean skills that gained observations of a fall elsewhere."""
    direct = [0] * 18
    hits = [0] * 18
    shared = [0] * 18
    failed = [0] * 18
    for path in text.split("/"):
        if not path:
            continue
        origin = int(path[0], 36)
        fall = path[-1] == "1"
        direct[origin] += 1
        hits[origin] += fall
        for letter in set(path[4::4]) - {path[0]}:
            state = int(letter, 36)
            shared[state] += 1
            failed[state] += fall
    return zip(direct, hits, shared, failed, strict=True)


class Study(Paired):
    def __init__(self):
        super().__init__()
        self.transitions = defaultdict(lambda: [0] * 10)

    def observe(self, rows, panel, draw, band, seed):
        _, _, _, _, law, paid = take(rows, "case", draw, band, 96)
        require(float(law) == level(seed, draw, band) and paid == "432", "setup")
        require(law not in self.seen, "repeated law")
        self.seen.add(law)
        _, setup = take(rows, "setup")
        require(setup, "missing calibration")
        traces = {}
        for mode in MODES:
            tokens = take(rows, "calls", mode)[2:]
            require(len(tokens) == 18, "missing root")
            for s, token in enumerate(tokens):
                work, prefix = prefix_row(token, band, s, 96, mode)
                require(
                    len(token.partition("|")[2]) == 4 * (work[0] + work[2]),
                    "missing order",
                )
                if panel in BLIND:
                    key = band, 96, mode
                    self.cost[key][0] += 1
                    for j, v in enumerate(work, 1):
                        self.cost[key][j] += v
                    for j, v in enumerate(prefix):
                        self.prefix[key][j] += v
            _, _, _, _, _, _, traces[mode] = take(rows, "evidence", mode)
        self.draws[panel, band, 96].append((draw, float(law)))
        actions = {}
        same = {}
        for name in NAMES:
            row = take(rows, "policy", name)
            x = scores(row, band)
            actions[name] = row[2]
            require(same.setdefault(row[2], x) == x, "inconsistent score")
            self.data[panel, band, 96][name].append(x)
        if panel in BLIND:
            for mode, text in traces.items():
                for s, (n, h, m, k) in enumerate(evidence(text)):
                    before = actions[mode][s] == "3"
                    after = actions["s" + mode][s] == "3"
                    exposed = n > 0 and h == 0 and k > 0
                    counts = self.transitions[BANDS[band], mode, s]
                    for j, v in enumerate(
                        (
                            1,
                            n,
                            h,
                            m,
                            k,
                            before,
                            after,
                            exposed,
                            exposed and before,
                            exposed and before and not after,
                        )
                    ):
                        counts[j] += v

    def load_paths(self, folder, seeds, checks, outcomes, panels):
        for name, seed in seeds.items():
            start, n = panels[name]
            timing = (folder / f"{name}.time.tsv").read_text().splitlines()
            for line, mode in zip(timing, MODES, strict=True):
                label, *fields = line.split()
                sample, prefix, trace, direct, suffix = times = list(map(int, fields))
                require(
                    label == mode
                    and trace >= 0
                    and min(direct, suffix) > 0
                    and 0 <= prefix < sample - trace,
                    "timing",
                )
                require(prefix == 0 or mode in ("p", "g"), "prefix timing")
                if name in BLIND:
                    for j, t in enumerate(times):
                        self.timing[mode][j] += t
            checksum = hashlib.sha256()
            with lzma.open(folder / f"{name}.csv.xz") as source:
                rows = csv.reader(stream(source, checksum, checks, outcomes))
                for draw in range(start, start + n):
                    for b in (2, 3):
                        self.observe(rows, name, draw, b, seed)
                require(next(rows, None) is None, "extra records")
            self.checks.append(f"{checksum.hexdigest()}  {name}.csv\n")

    def coverage(self):
        header = [
            "band",
            "mode",
            "state",
            "draws",
            "direct",
            "hits",
            "shared",
            "shared_hits",
            "direct_selected",
            "suffix_selected",
            "exposed",
            "exposed_selected",
            "switched",
        ]
        return table([header, *[(*k, *v) for k, v in self.transitions.items()]])


def verifier(work):
    code = (BASE.parent / "reuse/replay.rs").read_text().split("#[derive(Default)]")[0]
    (work / "histograms.rs").write_text(code[code.index("use std::") :])
    for name in ("verify.rs", "order.rs"):
        shutil.copyfile(BASE / name, work / name)
    shutil.copyfile(HERE / "reconstruct.rs", work / "reconstruct.rs")
    edit(
        work / "verify.rs",
        (
            ("mod order;", "mod order;\nmod reconstruct;"),
            ("let h: Vec<_> = fields[2..]", "let h: Vec<_> = fields[2..6]"),
            (
                "audit(n, &setup, &h, &calls);",
                """audit(n, &setup, &h, &calls);
                for row in &calls {
                    assert!(row[4] < 24 && row[1] + row[3] + row[4] == 96);
                }""",
            ),
            (
                "assert!(orders[s].is_empty());",
                "reconstruct::fixed(mode, &orders[s], trace, s, &calls[s], &h[0]);",
            ),
            ("&merge(&h, &[1, 2, 3])", "&reconstruct::extend(&h, fields[6], &orders)"),
            ('format!("tail{mode}")', 'format!("s{mode}")'),
        ),
    )
    return work / "verify.rs"


def replay(study, folder, seeds, work, panels=PANELS):
    count = sum(panels[p][1] for p in seeds) * 2 * len(NAMES)
    binary = work / "verify"
    subprocess.run([*RUST, verifier(work), "-o", binary], check=True)
    with (
        forward(True, count) as scoring,
        subprocess.Popen([binary, str(count)], stdin=subprocess.PIPE) as checks,
    ):
        try:
            study.load_paths(folder, seeds, checks.stdin, scoring, panels)
        finally:
            checks.stdin.close()
        require(checks.wait() == 0, "eligibility or policy reconstruction failed")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--selection", action="store_true")
    group.add_argument("--export", type=Path)
    args = parser.parse_args()
    seeds = keys(args.seeds, "select" if args.selection else "all")
    study = Study()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        count = replay(study, args.records, seeds, work)
        refs, selection = choose(study.data)
        if args.selection:
            print(selection, end="")
            return
        require(selection == (HERE / "selection.tsv").read_text(), "selection changed")
        require(
            digest(HERE / "selection.tsv")
            == (HERE / "selection.sha256").read_text().split()[0],
            "selection seal",
        )
        results = {
            "records.sha256": "".join(study.checks),
            "costs.tsv": study.costs(),
            "coverage.tsv": study.coverage(),
        }
        if not args.export:
            require(
                results["records.sha256"] == (HERE / "records.sha256").read_text(),
                "changed observations",
            )
        results.update(analyze(study, refs, work))
    if args.export:
        args.export.mkdir()
    for name, content in results.items():
        if args.export:
            (args.export / name).write_text(content)
        else:
            require(content == (HERE / name).read_text(), f"changed {name}")
    print(
        f"Verified {count} policies from complete traces and independently scored them."
    )
    print("Blind seconds for sampling, prefix, encoding, Direct, and Suffix.")
    for mode, times in study.timing.items():
        print(mode, *(f"{v / 1e9:.6f}" for v in times))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"suffix check failed: {error}")
