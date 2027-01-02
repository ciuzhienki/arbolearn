# usage: python3 -BS runner.py --records DIR [--phase select|blind|repeat]
"""Collect the minimum-probe experiment using the frozen search and reuse code."""

import argparse
import hashlib
import lzma
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "reuse"
sys.path[:0] = [str(HERE.parent), str(PRIOR)]

from fresh import instrument, sources
from sample import ROOT, RUST, digest

PANELS = {
    "development": (12000, 96),
    "validation": (13000, 96),
    "blind1": (14000, 384),
    "blind2": (15000, 384),
}
FIXED = ("0", "25", "50", "75", "max", "p")
MODES = (*FIXED[:-1], "u", "p", "g")
NAMES = tuple(prefix + mode for mode in MODES for prefix in ("", "tail"))


def fingerprint():
    if sources() != (PRIOR / "sources.tsv").read_text():
        raise ValueError("use the frozen measurement source package")
    names = (
        "../reuse/sources.tsv",
        "../reuse/seeds.tsv",
        "../seeds.tsv",
        "protocol.md",
        "commitments.tsv",
        "runner.py",
        "floor.rs",
        "verify.rs",
        "order.rs",
        "resample.rs",
        "check.py",
        "outcomes.py",
    )
    return "".join(f"{digest(HERE / name)}\t{name}\n" for name in names)


def keys(path, phase):
    if fingerprint() != (HERE / "sources.tsv").read_text():
        raise ValueError("source changed")
    labels = tuple(PANELS)
    if phase == "select":
        labels = labels[:2]
    if phase == "blind":
        labels = labels[2:]
        if (
            digest(HERE / "selection.tsv")
            != (HERE / "selection.sha256").read_text().split()[0]
        ):
            raise ValueError("selection changed")
    commitments = dict(
        row.split() for row in (HERE / "commitments.tsv").read_text().splitlines()
    )
    previous = {
        int(row.split()[1]) >> 16
        for folder in (HERE.parent, PRIOR)
        for row in (folder / "seeds.tsv").read_text().splitlines()
    }
    result = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        label, number = raw.decode().split()
        if label in result or hashlib.sha256(raw).hexdigest() != commitments.get(label):
            raise ValueError("invalid seed commitment")
        seed = int(number)
        if not 0 <= seed < 2**64 or seed >> 16 in previous:
            raise ValueError("overlapping draw streams")
        previous.add(seed >> 16)
        result[label] = seed
    if not set(labels) <= result.keys():
        raise ValueError("missing seed")
    return {label: result[label] for label in labels}


def edit(path, pairs):
    text = path.read_text()
    for before, after in pairs:
        if text.count(before) != 1:
            raise ValueError(f"unexpected collector source near {before}")
        text = text.replace(before, after)
    path.write_text(text)


def assemble(work):
    """Add one private allocation branch. Read Joint with and without the suffix."""
    path = instrument(work)
    shutil.copyfile(HERE / "floor.rs", path.parent / "floor.rs")
    edit(
        work / "search.rs",
        (
            ("    Uncertain,\n", "    Uncertain,\n    Prefix(bool),\n"),
            (
                "pub struct Evidence {",
                "pub struct Evidence {\n    pub prefix_ns: u128,",
            ),
            (
                "let mut last_probe = None;",
                """let mut last_probe = None;
        let mut prefix_ns = 0;
        let mut prefix_start = (matches!(mode, Mode::Prefix(_)) && self.task.skill(self.state))
            .then(std::time::Instant::now);""",
            ),
            (
                "cost.record(a, self.task, step);",
                """cost.record(a, self.task, step);
            if cost.calls >= self.cap / 4
                && let Some(start) = prefix_start.take()
            {
                assert_eq!(cost.visits, 0);
                prefix_ns = start.elapsed().as_nanos();
            }""",
            ),
            ("ledger: cost,", "ledger: cost,\n            prefix_ns,"),
            (
                "let next = match mode {",
                """let next = match mode {
            Mode::Prefix(resume) => {
                if let Some(a) = crate::floor::requested(self, cost.calls, remaining) {
                    return Some(a);
                }
                return if resume {
                    self.request(data, Mode::Uncertain, cost, spread)
                } else {
                    None
                };
            }""",
            ),
        ),
    )
    source = path.read_text()
    declarations = source[
        source.index("const MODES:") : source.index("#[derive(Default")
    ]
    edit(
        path,
        (
            (declarations, "mod floor;\nuse floor::MODES;\n"),
            (
                "views: [Duration; 5]",
                "prefix_ns: u128,\n    log_ns: u128,\n    views: [Duration; 2]",
            ),
            ("t.collect.as_nanos(),", "t.collect.as_nanos(), t.prefix_ns, t.log_ns,"),
            ('"{label}\\t{}\\t{}"', '"{label}\\t{}\\t{}\\t{}\\t{}"'),
            ("[Clock; 6]", "[Clock; 8]"),
            ("[Clock::default(); 6]", "[Clock::default(); 8]"),
            (
                "let row = root.run(mode);",
                """let row = root.run(mode);
                clock.prefix_ns += row.prefix_ns;
                let timer = Instant::now();
                let mut trace = floor::trace(&root, mode, &row);
                if matches!(label, "u" | "g") {
                    floor::ordered(&mut trace, &row, &log.borrow());
                }
                clock.log_ns += timer.elapsed().as_nanos();""",
            ),
            (
                "ledgers.push(record(task, s, &row, &log.into_inner(), &mut hist));",
                "ledgers.push((record(task, s, &row, &log.into_inner(), &mut hist), trace));",
            ),
            ("for numbers in ledgers", "for (numbers, trace) in ledgers"),
            ('write!(out, ",{}", numbers', 'write!(out, ",{}:{trace}", numbers'),
            (
                "for (i, (p, j, include)) in VIEWS.into_iter().enumerate() {",
                'for (i, (name, include)) in [("", &[0, 1, 2][..]), ("tail", &[0, 1, 2, 3][..])].into_iter().enumerate() {',
            ),
            ("let [plain, joint]", "let [_, joint]"),
            (
                'policies.push((format!("{p}{label}"), plain));\n                policies.push((format!("{j}{label}"), joint));',
                'policies.push((format!("{name}{label}"), joint));',
            ),
            ("use search::{Evidence, Mode, Root};", "use search::{Evidence, Root};"),
        ),
    )
    return path


def build(work, test=False):
    library, binary = work / "libarbolearn.rlib", work / "minimum"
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
    command = [*RUST, "--extern", f"arbolearn={library}", assemble(work), "-o", binary]
    if test:
        subprocess.run([*command, "--test"], check=True)
        subprocess.run([binary, "--test-threads=1"], check=True)
    subprocess.run(command, check=True)
    return binary


def collect(binary, output, seeds, panels=PANELS):
    output.mkdir(parents=True, exist_ok=True)
    for panel, seed in seeds.items():
        command = [binary, str(seed), *map(str, panels[panel])]
        with (
            (output / f"{panel}.time.tsv").open("xb") as timing,
            lzma.open(output / f"{panel}.csv.xz", "xb", preset=2) as sink,
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=timing) as proc,
        ):
            while chunk := proc.stdout.read(1 << 18):
                sink.write(chunk)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--records", type=Path)
    action.add_argument("--fingerprint", action="store_true")
    parser.add_argument(
        "--phase", choices=("select", "blind", "repeat"), default="repeat"
    )
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    if args.fingerprint:
        print(fingerprint(), end="")
        return
    with TemporaryDirectory() as tmp:
        phases = ("select", "blind") if args.phase == "repeat" else (args.phase,)
        binary = None
        for phase in phases:
            seeds = keys(args.seeds, phase)
            if phase == "blind":
                chosen = subprocess.check_output(
                    [
                        sys.executable,
                        "-BS",
                        HERE / "check.py",
                        "--records",
                        args.records,
                        "--seeds",
                        args.seeds,
                        "--selection",
                    ]
                )
                if chosen != (HERE / "selection.tsv").read_bytes():
                    raise ValueError("frozen choices disagree with replay")
            binary = binary or build(Path(tmp))
            collect(binary, args.records, seeds)
            keys(args.seeds, phase)


if __name__ == "__main__":
    main()
