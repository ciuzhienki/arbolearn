"""Create a local Rust source preview with examples and offline tests.

Run from the checkout with Python 3.11 or later. Uses the working files, including new modules. Does not change the checkout, tag the release, or contact a registry.
"""

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

from measurement.catalog import (
    DIGEST,
    MANIFEST,
    datasets,
    digest,
    original,
    regular,
    relative,
    studies,
)
from measurement.checkout import study_sources
from measurement.storage import HashReader, inspect, transfer

PREFIX = "arbolearn-alpha"
STUDIES = "arbolearn-studies"
CRATES = (
    ".",
    "crates/envs",
    "crates/validation",
    "crates/device",
    "crates/burn",
)
WORKSPACES = (".", "crates/device", "crates/burn")


def workspaces():
    yield from WORKSPACES
    if Path("crates/bench/go/Cargo.toml").is_file():
        yield "crates/bench/go"


def sources():
    # A historical study copy has its own workspace layout. Resolve from that tree even when this script was imported from today's checkout.
    bench = Path("crates/bench")
    if not bench.is_dir():
        bench = Path("bench")
    runner = bench / "runner" if (bench / "runner/Cargo.toml").is_file() else bench
    for name in (
        "LICENSE.txt",
        ".rustfmt.toml",
        ".clippy.toml",
        "crates/envs/python/gym_worker.py",
    ):
        yield Path(name)
    go = bench / "go"
    players = [go] if (go / "Cargo.toml").is_file() else []
    kernels = [
        path
        for path in (Path("crates") / name for name in ("mdp", "numerics", "sampling"))
        if (path / "Cargo.toml").is_file()
    ]
    for crate in (*CRATES, *kernels, runner, *players):
        yield Path(crate, "Cargo.toml")
        for folder in ("src", "examples", "tests"):
            yield from code(Path(crate, folder))
    for workspace in workspaces():
        yield Path(workspace, "Cargo.lock")
    yield from code(Path("crates/burn/bench"))

    # Some Cargo examples share modules with the benchmark harness.
    base = bench / "compare"
    # These probes need generated files outside the Cargo examples.
    yield from code(base / "budget", exclude=("ppo", "return_plan/lookup"))
    for subdir in (
        "options",
        "paired",
        "representation/aggregation",
        "representation/mountain",
        "representation/tabular",
    ):
        yield from code(base / subdir)
    rules = base / "src/othello"
    if (rules / "adapter.rs").is_file():
        yield rules / "adapter.rs"
        yield rules / "bitboard.rs"
    else:
        # The measured trees predate both independent libraries.
        for name in (
            "board",
            "bitboard",
            "checks",
            "state",
            "select",
            "solver",
            "solver_tests",
        ):
            yield rules / f"{name}.rs"
    yield from (base / "settled").glob("*.rs")
    yield base / "representation/observation.rs"


def code(folder, *, exclude=()):
    for path in folder.rglob("*"):
        if any(path.is_relative_to(folder / name) for name in exclude):
            continue
        if path.suffix in (".rs", ".cu", ".h"):
            yield path


def study_files(groups, records):
    """Include the selected historical readers, their verified inputs, and the compute studies."""
    for folder in (
        "bench/measurements",
        "bench/compare",
        "docs/alpha",
        "docs/design",
        "docs/performance",
        "crates/device/bench",
        "crates/validation/examples",
        "scripts/measurement",
        "scripts/data",
        "data",
    ):
        for path in Path(folder).rglob("*"):
            if path.is_file() and not any(
                part.startswith(".") or part in {"__pycache__", "target"}
                for part in path.parts
            ):
                yield path
    yield Path("scripts/log")
    yield Path("scripts/measurements.py")
    yield Path("scripts/package-alpha.py")
    yield Path("scripts/bench/compute")
    yield Path("scripts/bench/clock")
    yield Path("scripts/test/review")
    yield Path("scripts/test/parallel")
    yield Path("scripts/test/compute")
    yield Path("scripts/test/regressions")
    yield Path("docs/paired-benchmarks.md")
    for group in groups:
        yield Path(original(group["source"]["inventory"]))
        yield from (Path(original(name)) for name in group["protocols"])
    yield Path("scripts/test/studies")
    yield Path("scripts/test/forward")
    yield Path("scripts/test/values")
    yield from study_inventories(records)


def study_inventories(records):
    """Find the original studies from the catalog even if an inventory went missing."""
    panels = Path("docs/performance/generalization")
    refresh = Path("bench/compare/training/quality/refresh")
    decisions = refresh / "decisions"
    roots = (refresh, panels / "replication", panels / "transfer-budget")
    folders = {}
    for path in records:
        if any(path.is_relative_to(root) for root in roots):
            folders.setdefault(path.parent, set()).add(path)
    for folder, required in folders.items():
        yield folder / "summary.tsv"
        yield folder / "review.py"
        if folder != panels / "replication":
            yield folder / "protocol.sha256"
        names = ["records.sha256"]
        if folder == decisions / "system":
            yield folder / "setup-protocol.sha256"
            names.append("setup-records.sha256")
        elif folder.is_relative_to(decisions):
            names.append("commitment.sha256")
        checked = set()
        for name in names:
            inventory = folder / name
            yield inventory
            checked.update(commitments(inventory, records))
        if missing := required - checked:
            raise ValueError(f"missing from original inventories: {min(missing)}")
        yield from sorted(checked)


def commitments(path, records):
    """Keep the original single-directory study inventories binding."""
    seen = set()
    for row in regular(path).read_text().splitlines():
        checksum, entry = row.split("  ", 1)
        if (
            not DIGEST.fullmatch(checksum)
            or relative(entry).name != entry
            or entry in seen
        ):
            raise ValueError(f"invalid inventory entry in {path}")
        seen.add(entry)
        record = path.parent / entry
        # The archive writer checks cataloged bytes as it streams them.
        actual = records[record]["sha256"] if record in records else digest(record)
        if actual != checksum:
            raise ValueError(f"record changed: {record}")
        yield record
    if not seen:
        raise ValueError(f"empty inventory in {path}")


def quick_start(prefix):
    if prefix == STUDIES:
        # The oldest measured revision predates several current public modules.
        text = """# Offline Study Checks

This package contains the original readers and the historical library revisions
they use. Use the separate source package for current examples and APIs.

From the extracted directory, check the [measurement inventory](bench/measurements/README.md)
and rebuild the [CPU comparisons](docs/alpha/compute.md).
The reviewers check their source files against the description used for each experiment.
The [measurement guide](bench/measurements/README.md) explains the SHA-256 checks and the separate checkout commands for new training.

```sh
sha256sum --quiet -c FILES.sha256
python3 -EsB scripts/data verify --files . --package search --package learning --package execution
scripts/test/review
```

The [review](scripts/test/review) uses Bash, Python 3.11 or newer with its standard
library, GNU Coreutils, `xargs`, Git, `patch`, `diff`, Cargo and Rust 1.91 or newer.
Use [the compute check](scripts/test/compute) to rebuild the latest tables.
To check the earlier CPU studies
alone, use `scripts/test/studies --jobs 4` with up to four concurrent reviewers.

With Rust 1.91 or newer, run [`scripts/test/forward`](scripts/test/forward)
to recompute the skill policy scores. With Cargo, run
[`scripts/test/values`](scripts/test/values) to check the checkpoint policies
against the Rust task models. All three scripts work offline without training.
Some links in the research notes refer to the full checkout, including the
older audit in `scripts/test/archive`.
"""
    else:
        source = regular(Path("docs/alpha/start.md"))
        text = source.read_text().replace("](../../", "](")
    return text.replace('path = "../arbolearn', f'path = "../{prefix}').encode()


def build(prefix, destination, *, groups=(), stored=False):
    """Write sources first, then stream one verified attachment at a time."""
    paths = {Path("README.md"), *sources()}
    records = {}
    if prefix == STUDIES:
        records = {Path(f["path"]): f for group in groups for f in group["files"]}
        if paths.intersection(records):
            raise ValueError("record overlaps the source package")
        paths.update(study_files(groups, records))
        paths.difference_update(records)
    elif groups:
        raise ValueError("the source package cannot include measurements")
    digests = []
    with (
        destination.open("xb") as output,
        gzip.GzipFile(
            filename="", fileobj=output, mode="wb", mtime=0, compresslevel=6
        ) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as tar,
    ):

        def write(name, stream, size, mode=0o644):
            entry = tarfile.TarInfo(f"{prefix}/{name}")
            entry.mode = mode
            entry.size = size
            tar.addfile(entry, stream)

        for path in sorted(paths):
            if path == Path("README.md"):
                text = quick_start(prefix)
                write(path.name, io.BytesIO(text), len(text))
                checksum = hashlib.sha256(text).hexdigest()
            else:
                script = (
                    path.parent in (Path("scripts/test"), Path("scripts/bench"))
                    or path == Path("scripts/log")
                    or path.suffix == ".sh"
                )
                with regular(path).open("rb") as source:
                    stream = HashReader(source)
                    write(
                        path.as_posix(),
                        stream,
                        os.fstat(source.fileno()).st_size,
                        0o755 if script else 0o644,
                    )
                    checksum = stream.checksum.hexdigest()
            if prefix == STUDIES:
                digests.append(f"{checksum}  {path.as_posix()}\n")

        def record(item, stream):
            write(item["path"], stream, item["bytes"])
            digests.append(f"{item['sha256']}  {item['path']}\n")

        for group in groups:
            if stored:
                inspect(group, consume=record)
            else:
                for item in group["files"]:
                    with regular(Path(item["path"])).open("rb") as source:
                        transfer(source, None, item, consume=record)
        if digests:
            text = "".join(digests).encode()
            write("FILES.sha256", io.BytesIO(text), len(text))


def check_readme(archive, files, prefix):
    """Validate the links and dependency paths after rewriting the quick start."""

    def read(name):
        if name not in files:
            raise ValueError(f"missing quick start input in the source package: {name}")
        return archive.extractfile(name).read().decode()

    text = read(f"{prefix}/README.md")
    for url in re.findall(r"\]\(([^)]+)\)", text):
        path = url.partition("#")[0]
        if path and "://" not in path and f"{prefix}/{path}" not in files:
            raise ValueError(f"missing quick start link in the source package: {path}")
    for block in re.findall(r"```toml\n(.*?)```", text, re.DOTALL):
        table = tomllib.loads(block)
        for section in ("dependencies", "dev-dependencies"):
            for name, spec in table.get(section, {}).items():
                if isinstance(spec, dict) and "path" in spec:
                    path = Path(spec["path"]).relative_to("..")
                    manifest = tomllib.loads(read(f"{path}/Cargo.toml"))
                    if manifest["package"]["name"] != name:
                        raise ValueError(f"wrong quick start dependency for {name}")


def check_targets(path, prefix):
    """Detect omitted manifests and entry points, including auto-discovered targets."""
    with tarfile.open(path) as archive:
        files = {entry.name for entry in archive if entry.isfile()}
        check_readme(archive, files, prefix)

    def require(path):
        relative = Path(os.path.normpath(path)).relative_to(Path.cwd()).as_posix()
        if f"{prefix}/{relative}" not in files:
            raise ValueError(f"missing Cargo input in the source package: {relative}")

    for workspace in workspaces():
        metadata = subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--no-deps",
                "--offline",
                "--locked",
                "--format-version=1",
            ],
            cwd=workspace,
        )
        count = 0
        for package in json.loads(metadata)["packages"]:
            require(package["manifest_path"])
            for target in package["targets"]:
                require(target["src_path"])
                count += 1
        print(f"Checked {count} Cargo targets in {workspace}")


def publish(candidate, archive, checksum):
    """Install complete files without replacement. The archive appears last."""
    with candidate.open("rb") as stream:
        os.fsync(stream.fileno())
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    line = f"{value}  {archive.name}\n"
    staged = candidate.parent / checksum.name
    with staged.open("x", encoding="utf-8", newline="\n") as output:
        output.write(line)
        output.flush()
        os.fsync(output.fileno())
    os.link(staged, checksum)
    try:
        os.link(candidate, archive)
    except BaseException:
        # A competing builder may own either name. Only undo our own link.
        if not archive.exists() or not archive.samefile(candidate):
            with contextlib.suppress(FileNotFoundError):
                if os.path.samestat(checksum.lstat(), staged.lstat()):
                    checksum.unlink()
        raise
    print(line, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--studies",
        action="store_true",
        help="include archived CPU decisions and offline checks",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("directory", type=Path, nargs="?")
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify the quick start and Cargo targets offline without writing a package",
    )
    options = parser.parse_args()
    prefix = STUDIES if options.studies else PREFIX
    root = Path.cwd()
    extracted = (root / "FILES.sha256").is_file()
    directory = options.directory or (root.parent if extracted else root) / "dist"
    archive = directory / f"{prefix}.tar.gz"
    checksum = directory / f"{archive.name}.sha256"
    if not options.check:
        if extracted and directory.resolve().is_relative_to(root):
            parser.error("choose a destination outside the extracted package")
        if archive.exists() or checksum.exists():
            parser.error("use a fresh directory to preserve the existing package")
        directory.mkdir(parents=True, exist_ok=True)
    # Avoid placing the complete archive on a memory-backed system volume.
    scratch = directory
    if options.check:
        scratch = None
        if options.studies and not extracted and not os.environ.get("TMPDIR"):
            scratch = root / "archives/lab"
            scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        candidate = Path(temp).absolute() / archive.name
        if options.studies:
            groups = studies(datasets(MANIFEST.read_bytes()).values())
            with (
                study_sources(root, groups) as (tree, stored),
                contextlib.chdir(tree),
            ):
                build(prefix, candidate, groups=groups, stored=stored)
                check_targets(candidate, prefix)
        else:
            build(prefix, candidate)
            check_targets(candidate, prefix)
        if not options.check:
            publish(candidate, archive, checksum)


if __name__ == "__main__":
    main()
