"""Check working-tree or staged experimental data without reading build products."""

import csv
import io
import os
import re
import subprocess
from pathlib import Path

from .catalog import (
    INDEX,
    MANIFEST,
    RETAINED,
    check_references,
    current,
    datasets,
    regular,
    relative,
    render,
    require,
    select,
)
from .relocation import LAYOUT

EXPLAIN = 100_000
LIMIT = 1_000_000
DATA = {
    ".7z",
    ".arrow",
    ".bin",
    ".bz2",
    ".csv",
    ".dat",
    ".feather",
    ".gz",
    ".h5",
    ".hdf5",
    ".json",
    ".jsonl",
    ".log",
    ".lz4",
    ".ndjson",
    ".npy",
    ".npz",
    ".parquet",
    ".pkl",
    ".out",
    ".data",
    ".pgn",
    ".raw",
    ".rec",
    ".pickle",
    ".trace",
    ".np",
    ".pt2",
    ".pt",
    ".safetensors",
    ".sqlite",
    ".tar",
    ".tgz",
    ".tsv",
    ".xz",
    ".zip",
    ".zst",
}


def git(root, *options, **arguments):
    return subprocess.check_output(["git", *options], cwd=root, **arguments)


def working(root):
    names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in names.rstrip(b"\0").split(b"\0"):
        if not name:
            continue
        path = Path(os.fsdecode(name))
        item = root / path
        require(
            not (item.is_symlink() and experiment(path, LIMIT + 1)),
            f"unexpected data link {path}",
        )
        if item.is_file():
            yield path, item.stat().st_size


def index(root):
    """Use index objects even when a working file is only partially staged."""
    files = {}
    for entry in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        metadata, name = entry.split(b"\t", 1)
        mode, oid, stage = metadata.split()
        require(stage == b"0", f"unmerged path {os.fsdecode(name)}")
        require(
            not (mode == b"120000" and experiment(Path(os.fsdecode(name)), LIMIT + 1)),
            f"unexpected data link {os.fsdecode(name)}",
        )
        if mode != b"160000":
            files[Path(os.fsdecode(name))] = oid
    sizes = git(
        root,
        "cat-file",
        "--batch-check=%(objectsize)",
        input=b"".join(oid + b"\n" for oid in files.values()),
    )
    return dict(zip(files, map(int, sizes.splitlines()), strict=True))


def experiment(path, size=0):
    """Classify data formats independently of source length."""
    if path.parts[0] in {".config", "vendor"}:
        return False
    if path.suffix.lower() in DATA:
        return True
    if path.suffix.lower() == ".txt" and path.name not in {"LICENSE.txt", "NOTICE.txt"}:
        return True
    if path.name in {"LICENSE.txt", "NOTICE.txt", "SHA256SUMS"}:
        return False
    if path.parts[0] == "scripts" and not path.suffix:
        return False  # The command-line entry points use shebangs.
    study = {
        "bench",
        "experiments",
        "research",
        "data",
        "records",
        "results",
        "performance",
    }
    if not study.intersection(path.parts[:-1]) and size <= EXPLAIN:
        return False
    # Include unknown formats in experiment directories, even with small shards.
    # Source code and documentation have their own checks.
    return path.suffix.lower() not in {
        ".rs",
        ".py",
        ".sh",
        ".bash",
        ".go",
        ".java",
        ".r",
        ".tsx",
        ".jsx",
        ".cl",
        ".metal",
        ".wgsl",
        ".toml",
        ".jsonc",
        ".lock",
        ".md",
        ".cu",
        ".c",
        ".cc",
        ".cpp",
        ".h",
        ".hpp",
        ".patch",
        ".jl",
        ".sha256",
        ".bib",
        ".html",
        ".js",
        ".ts",
        ".css",
        ".svg",
        ".yaml",
        ".yml",
    }


def declarations(data):
    rows = csv.DictReader(io.StringIO(data.decode()), delimiter="\t")
    require(
        rows.fieldnames == ["path", "role", "purpose"], f"invalid header in {RETAINED}"
    )
    result = {}
    for row in rows:
        name = relative(row["path"])
        require(
            name not in result and None not in row,
            f"invalid or duplicate entry for {name}",
        )
        require(
            row["role"] in {"fixture", "protocol", "summary", "manifest"},
            f"invalid role for {name}",
        )
        result[name] = (row["role"], row["purpose"] or "")
    return result


def retained(data):
    return {path: purpose for path, (_, purpose) in declarations(data).items()}


def audit(root):
    """Compare the worktree with the index and the published or local catalog."""
    files = dict(working(root))
    staged = index(root)
    roles = declarations(regular(root / RETAINED).read_bytes())
    catalog = datasets(regular(root / MANIFEST).read_bytes())
    dependencies = {}
    records = {}
    for key, group in catalog.items():
        required = select(catalog, [key], review=True)
        dependencies[key] = [item["id"] for item in required]
        for record in group["files"]:
            records[
                current(relative(record["path"]))
                if LAYOUT in files
                else relative(record["path"])
            ] = (key, record["bytes"])

    rows = []
    for path in sorted(files.keys() | staged.keys() | roles.keys() | records.keys()):
        size = max(files.get(path, 0), staged.get(path, 0))
        if path not in roles and path not in records and not experiment(path, size):
            continue
        key, stored = records.get(path, (None, None))
        role, purpose = roles.get(path, (None, None))
        rows.append(
            {
                "path": path.as_posix(),
                "working_bytes": files.get(path),
                "index_bytes": staged.get(path),
                "role": role,
                "purpose": purpose,
                "dataset": key,
                "record_bytes": stored,
            }
        )
    return {"files": rows, "review_datasets": dependencies}


def violations(files, allowed, archived):
    numbered = {}
    for path, size in sorted(files.items()):
        if path.is_relative_to("archives/lab") or path.is_relative_to("dist"):
            yield f"{path} belongs outside Git"
        elif path in archived:
            yield f"{path} is an archived record, keep the original in archives/lab/"
        elif experiment(path, size) or path in allowed:
            pattern = re.sub(r"\d+", "#", path.as_posix())
            if pattern != path.as_posix() and path in allowed:
                numbered.setdefault(pattern, []).append(size)
            # The catalog names thousands of files, each on a line of its own.
            if size > LIMIT and path != MANIFEST:
                yield f"{path} is {size} bytes (limit {LIMIT}), archive the dataset"
            elif path not in allowed:
                yield f"{path} is unclassified, keep raw data in archives/lab/ or document a protocol in {RETAINED}"
            elif not allowed[path].strip():
                yield f"{path} is {size} bytes, document its purpose in {RETAINED}"
    for pattern, sizes in numbered.items():
        if len(sizes) > 1 and sum(sizes) > LIMIT:
            yield f"{pattern} totals {sum(sizes)} bytes across {len(sizes)} numbered files, archive the experiment together"
    for path in sorted(allowed.keys() - files.keys()):
        yield f"missing declared file {path}"


def metadata_only(roles):
    """Renaming the role of a data file does not make it a protocol."""
    tables = {
        MANIFEST,
        RETAINED,
        current("bench/compare/patches.tsv"),
    }
    for path, (role, _) in roles.items():
        require(
            role in {"protocol", "manifest"}
            and (path.suffix.lower() not in DATA or path in tables),
            f"test data belongs outside Git: {path}",
        )


def check(root, staged=False, *, quiet=False):
    files = index(root) if staged else dict(working(root))

    def read(path):
        require(path in files, f"missing {path}")
        if staged:
            return git(root, "show", f":{path}")
        return (root / path).read_bytes()

    allowed = retained(read(RETAINED))
    groups = select(datasets(read(MANIFEST)), [], review=True)
    check_references(groups, read)
    require(
        read(INDEX) == render(groups).encode(),
        f"rebuild the index with python3 -BS scripts/measurements.py index > {INDEX}",
    )
    archived = {relative(item["path"]) for group in groups for item in group["files"]}
    count = len(archived)
    if LAYOUT in files:
        from .samples import read_group

        read_group(read)
        archived.update({current(path) for path in archived})
        metadata_only(declarations(read(RETAINED)))
    failures = list(violations(files, allowed, archived))
    require(not failures, "\n".join(failures))
    if quiet:
        return
    print(
        f"Checked {len(allowed)} declared files and {count} external records in {MANIFEST}"
    )
