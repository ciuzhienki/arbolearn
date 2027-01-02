# usage: python3 -BS sample.py --records DIR [--phase select|blind|all]
"""Build and replay the risk study without external dependencies."""

import argparse
import hashlib
import lzma
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PANELS = {
    "development": (0, 96),
    "validation": (1000, 96),
    "blind1": (2000, 384),
    "blind2": (3000, 384),
}
MODES = ("0", "25", "50", "75", "a", "u")
RUST = ("rustc", "--edition=2024", "-Copt-level=3", "-Ccodegen-units=1")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fingerprint():
    paths = [
        HERE / "protocol.md",
        HERE / "commitments.tsv",
        HERE / "sample.py",
        HERE / "design.py",
        *HERE.glob("*.rs"),
    ]
    core = "".join(
        f"{digest(p)}  {p.relative_to(ROOT)}\n"
        for p in sorted((ROOT / "src").rglob("*.rs"))
    )
    return "".join(f"{digest(p)}\t{p.name}\n" for p in sorted(paths)) + (
        f"{hashlib.sha256(core.encode()).hexdigest()}\tsrc/**/*.rs\n"
    )


def seeds(path, expected):
    checks = dict(
        line.split() for line in (HERE / "commitments.tsv").read_text().splitlines()
    )
    values = {}
    for raw in path.read_bytes().splitlines(keepends=True):
        panel, seed = raw.decode().split()
        if panel in values or hashlib.sha256(raw).hexdigest() != checks.get(panel):
            raise ValueError(f"bad seed commitment for {panel}")
        values[panel] = int(seed)
    if not set(expected) <= values.keys() or len(set(values.values())) != len(values):
        raise ValueError("missing or repeated seed")
    return values


def build(work):
    library = work / "libarbolearn.rlib"
    binary = work / "risk"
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
        [*RUST, "--extern", f"arbolearn={library}", HERE / "collect.rs", "-o", binary],
        check=True,
    )
    return binary


def run(binary, panel, seed, output):
    start, count = PANELS[panel]
    args = [binary, str(seed), str(start), str(count)]
    # Keep nondeterministic timings outside the reproducible CSV stream.
    with (
        (output / f"{panel}.time.tsv").open("xb") as timing,
        lzma.open(output / f"{panel}.csv.xz", "xb", preset=2) as sink,
        subprocess.Popen(args, stdout=subprocess.PIPE, stderr=timing) as proc,
    ):
        while chunk := proc.stdout.read(1 << 18):
            sink.write(chunk)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--records", type=Path)
    action.add_argument("--fingerprint", action="store_true")
    parser.add_argument("--phase", choices=("select", "blind", "all"), default="all")
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    if args.fingerprint:
        print(fingerprint(), end="")
        return
    expected = (HERE / "sources.tsv").read_text()
    if fingerprint() != expected:
        raise ValueError("collector or protocol changed")
    panels = tuple(PANELS)
    if args.phase == "select":
        panels = panels[:2]
    if args.phase == "blind":
        panels = panels[2:]
        if (
            digest(HERE / "selection.tsv")
            != (HERE / "selection.sha256").read_text().split()[0]
        ):
            raise ValueError("selection changed before blind replay")
    chosen = seeds(args.seeds, panels)
    args.records.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        binary = args.binary or build(Path(temp))
        for panel in panels:
            run(binary, panel, chosen[panel], args.records)
    if fingerprint() != expected:
        raise ValueError("collector or protocol changed during replay")


if __name__ == "__main__":
    main()
