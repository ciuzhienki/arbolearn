# usage: python3 -BS sample_paths.py --records DIR [--phase select|blind|repeat]
"""Collect complete Bridge commands and fit both readouts on each paid sample."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "minimum"
sys.path.insert(0, str(BASE))

import runner
from runner import ROOT, RUST, digest, edit

PANELS = {
    "development": (20000, 96),
    "validation": (21000, 96),
    "blind1": (22000, 768),
    "blind2": (23000, 768),
}
MODES = ("0", "25", "50", "75", "u", "p", "g")
NAMES = tuple(prefix + mode for mode in MODES for prefix in ("", "s"))


def fingerprint():
    if runner.fingerprint() != (BASE / "sources.tsv").read_text():
        raise ValueError("use the frozen measurement source package")
    files = (
        "../minimum/sources.tsv",
        "../minimum/seeds.tsv",
        "../design.py",
        "../review.py",
        "../reuse/replay.rs",
        "../reuse/audit.py",
        "protocol.md",
        "commitments.tsv",
        "sample_paths.py",
        "routes.rs",
        "reconstruct.rs",
        "confirm.py",
        "analysis.py",
    )
    return "".join(f"{digest(HERE / name)}\t{name}\n" for name in files)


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
    committed = dict(
        row.split() for row in (HERE / "commitments.tsv").read_text().splitlines()
    )
    # All previous and new draw offsets lie strictly below 2**17.
    high = {
        int(row.split()[1]) >> 17
        for folder in (HERE.parent, HERE.parent / "reuse", BASE)
        for row in (folder / "seeds.tsv").read_text().splitlines()
    }
    seeds = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        label, number = raw.decode().split()
        if label in seeds or hashlib.sha256(raw).hexdigest() != committed.get(label):
            raise ValueError("invalid seed commitment")
        seed = int(number)
        if not 0 <= seed < 2**64 or seed >> 17 in high:
            raise ValueError("overlapping draw streams")
        high.add(seed >> 17)
        seeds[label] = seed
    if not set(labels) <= seeds.keys():
        raise ValueError("missing seed")
    return {label: seeds[label] for label in labels}


def assemble(work):
    path = runner.assemble(work)
    shutil.copyfile(HERE / "routes.rs", path.parent / "routes.rs")
    edit(
        path.parent / "floor.rs",
        (
            ("[(&str, Mode); 8]", "[(&str, Mode); 7]"),
            ('    ("max", Mode::Fixed(4)),\n', ""),
        ),
    )
    edit(
        path,
        (
            ("mod floor;", "mod floor;\nmod routes;"),
            ("[Clock; 8]", "[Clock; 7]"),
            ("[Clock::default(); 8]", "[Clock::default(); 7]"),
            ("for band in 0..4", "for band in 2..4"),
            ('if matches!(label, "u" | "g") {', "{"),
            ("for cap in [96, 768] {", "{\n        let cap = 96;"),
            (
                "let mut ledgers = vec![];",
                "let mut ledgers = vec![];\n            let mut paths = routes::Routes::default();",
            ),
            (
                "hist: &mut [Hist; 4],",
                "hist: &mut [Hist; 4], paths: &mut routes::Routes,",
            ),
            (
                "for &obs in first {",
                "paths.record(first);\n            for &obs in first {",
            ),
            (
                "&log.into_inner(), &mut hist)",
                "&log.into_inner(), &mut hist, &mut paths)",
            ),
            (
                'for (i, (name, include)) in [("", &[0, 1, 2][..]), ("tail", &[0, 1, 2, 3][..])].into_iter().enumerate() {',
                'for (i, name) in ["", "s"].into_iter().enumerate() {',
            ),
            (
                "let model = merge(task, &hist, include);",
                """let mut model = merge(task, &hist, &[0, 1, 2]);
                if i == 1 {
                    paths.share(&mut model);
                }""",
            ),
            (
                "encode(out, source)?;\n            }",
                "encode(out, source)?;\n            }\n            paths.write(out)?;",
            ),
        ),
    )
    return path


def build(work, tests=False):
    library, binary = work / "libarbolearn.rlib", work / "suffix"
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
    if tests:
        subprocess.run([*command, "--test"], check=True)
        subprocess.run([binary, "--test-threads=1"], check=True)
    subprocess.run(command, check=True)
    return binary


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
                selected = subprocess.check_output(
                    [
                        sys.executable,
                        "-BS",
                        HERE / "confirm.py",
                        "--records",
                        args.records,
                        "--seeds",
                        args.seeds,
                        "--selection",
                    ]
                )
                if selected != (HERE / "selection.tsv").read_bytes():
                    raise ValueError("selection replay failed")
            binary = binary or build(Path(tmp))
            runner.collect(binary, args.records, seeds, PANELS)
            keys(args.seeds, phase)


if __name__ == "__main__":
    main()
