# usage: python3 -BS trial.py --records DIR
"""Collect only the fixed 75% stream and save four paired policy tables."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "suffix"
sys.path.insert(0, str(PRIOR))

import sample_paths
from sample_paths import ROOT, RUST, digest, edit, runner

PANEL_SIZE = 3072
PANELS = {"blind1": (24000, PANEL_SIZE), "blind2": (28000, PANEL_SIZE)}
CAPS = (96, 192)
POLICIES = ("Primitive", "Force", "Suffix", "Interrupt")


def fingerprint():
    if sample_paths.fingerprint() != (PRIOR / "sources.tsv").read_text():
        raise ValueError("use the frozen measurement source package")
    files = (
        "../suffix/sources.tsv",
        "../suffix/seeds.tsv",
        "commitments.tsv",
        "protocol.md",
        "trial.py",
        "synthetic.rs",
        "verify.py",
        "results.py",
    )
    return "".join(f"{digest(HERE / name)}\t{name}\n" for name in files)


def keys(path):
    if fingerprint() != (HERE / "sources.tsv").read_text():
        raise ValueError("source changed")
    committed = dict(
        line.split() for line in (HERE / "commitments.tsv").read_text().splitlines()
    )
    previous = [
        int(line.split()[1]) >> 17
        for root in (HERE.parent, HERE.parent / "reuse", sample_paths.BASE, PRIOR)
        for line in (root / "seeds.tsv").read_text().splitlines()
    ]
    seeds = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        panel, number = raw.decode().split()
        if panel in seeds or hashlib.sha256(raw).hexdigest() != committed.get(panel):
            raise ValueError("invalid seed commitment")
        value = int(number)
        if not 0 <= value < 2**64:
            raise ValueError("invalid seed")
        seeds[panel] = value
        previous.append(value >> 17)
    if list(seeds) != list(PANELS) or len(set(previous)) != len(previous):
        raise ValueError("missing panel or overlapping seeds")
    return seeds


def assemble(work):
    path = sample_paths.assemble(work)
    edit(
        path,
        (
            ("{\n        let cap = 96;", "for cap in [96, 192] {"),
            ("[Clock; 7]", "[Clock; 4]"),
            ("[Clock::default(); 7]", "[Clock::default(); 4]"),
            (
                "for ((label, mode), clock) in MODES.into_iter().zip(clocks.iter_mut()) {",
                """for (label, mode) in MODES {
            if label != "75" { continue; }
            let clock = &mut clocks[2 * (band - 2) + cap / 96 - 1];""",
            ),
            (
                "for ((label, _), t) in MODES.into_iter().zip(clocks) {",
                """for (i, t) in clocks.into_iter().enumerate() {
        let label = format!("{}\\t{}", 2 + i / 2, 96 * (1 + i % 2));""",
            ),
            ('["", "s"]', '["Primitive", "Suffix"]'),
            (
                "paths.share(&mut model);",
                """paths.share(&mut model);
                } else {
                    for menu in &mut model { menu.truncate(task.primitives()); }""",
            ),
            (
                'policies.push((format!("{name}{label}"), joint));',
                """let (from, to, alt) = if i == 0 { (1, 3, "Force") } else { (3, 1, "Interrupt") };
                let other = joint.iter().enumerate().map(|(s, &a)| {
                    if a == from && task.skill(s) { to } else { a }
                }).collect();
                policies.push((name, joint));
                policies.push((alt, other));""",
            ),
        ),
    )
    return path


def build(work):
    library, binary = work / "libarbolearn.rlib", work / "trial"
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
        [*RUST, "--extern", f"arbolearn={library}", assemble(work), "-o", binary],
        check=True,
    )
    return binary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--records", type=Path)
    action.add_argument("--fingerprint", action="store_true")
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    args = parser.parse_args()
    if args.fingerprint:
        print(fingerprint(), end="")
    else:
        seeds = keys(args.seeds)
        with TemporaryDirectory() as tmp:
            runner.collect(build(Path(tmp)), args.records, seeds, PANELS)
        keys(args.seeds)
