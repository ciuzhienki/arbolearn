"""Check complete records, or repeat the registered cases with fresh clocks."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from audit import HERE, ROOT, WIDTH, keys, require, sha, verify
from report import Report

FILES = ("search.gz", "labels.gz")
INPUTS = [
    "oracle.py",
    "plan.py",
    "agreement/panels.py",
    "defaults/method.rs",
    "redraw/build.py",
    "redraw/redraw.rs",
    "prediction/build.py",
    "divisor/boxes.rs",
    "divisor/boxes.py",
    "divisor/decode.py",
    "divisor/design.py",
    "divisor/schedule.py",
    "backups/build.py",
    "backups/monitor.rs",
    "backups/ship.rs",
    "backups/study.py",
    "backups/selected.tsv",
    "backups/reveals.json",
    "backups/commitments.json",
    "promises/controls.rs",
    "promises/tasks.rs",
    "promises/panels.py",
    "promises/evidence.py",
    "promises/world.py",
    "promises/selection.tsv",
    "promises/reveals.json",
    "promises/commitments.json",
]


def mandatory():
    paths = {WIDTH / item for item in INPUTS}
    paths.update(HERE / item for item in ["protocol.md", "commitments.json"])
    for suffix in ["py", "rs"]:
        paths.update(HERE.glob("*." + suffix))
    paths.update(
        ROOT / item
        for item in [
            "src/_testing/dots.rs",
            "src/search.rs",
            "src/lib.rs",
            "src/search/_root/_quota.rs",
            "src/search/_root/_play.rs",
            "src/search/_root/_ranking.rs",
            "src/search/_backup/_mean.rs",
        ]
    )
    return paths


def sources():
    meta = json.loads((HERE / "freeze.json").read_bytes())
    source = (HERE / "source.sha256").read_bytes()
    require(meta["sources"] == sha(source), "wrong source inventory")
    for field, name in (
        ("protocol", "protocol.md"),
        ("commitments", "commitments.json"),
    ):
        require(meta[field] == sha((HERE / name).read_bytes()), field)
    files = set()
    for row in source.decode("ascii").splitlines():
        digest, name = row.split("  ")
        path = ROOT / name
        require(
            path.is_relative_to(ROOT)
            and path.resolve() == path
            and path not in files
            and sha(path.read_bytes()) == digest,
            "source " + name,
        )
        files.add(path)
    require(mandatory() <= files and len(files) == meta["inputs"], "incomplete sources")
    return meta


def stable(text):
    for line in text.splitlines():
        fields = line.split()
        clock = {"H": (7, 1), "E": (2, 1), "S": (15, 2), "P": (4, 2)}.get(fields[0])
        if clock:
            require(len(fields) == clock[0], "clock layout")
            line = " ".join(fields[: -clock[1]])
        yield line


def signatures(records):
    require({f.name for f in records.iterdir()} == set(FILES), "archive contents")
    originals = []
    draws = []
    for name in FILES:
        path = records / name
        require(path.is_file() and not path.is_symlink(), "invalid archive file")
        content = path.read_bytes()
        originals.append(f"{sha(content)}  {name}\n")
        text = gzip.decompress(content).decode("ascii")
        stable_data = ("\n".join(stable(text)) + "\n").encode()
        draws.append(f"{sha(stable_data)}  {name}\n")
    return {"records.sha256": "".join(originals), "decisions.sha256": "".join(draws)}


def collect(records, worker, lines):
    records.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        result = subprocess.run(
            [worker, name.split(".")[0]],
            input=("\n".join(lines) + "\n").encode(),
            stdout=subprocess.PIPE,
            check=False,
        )
        data = gzip.compress(result.stdout, compresslevel=6, mtime=0)
        with (records / name).open("xb") as f:
            f.write(data)
        print(name, len(data), sha(data), flush=True)
        result.check_returncode()


def review(records, worker=None, output=None, initial=None, source=False):
    if source or worker or initial:
        sources()
    path = initial or HERE / "reveals.json"
    lines = list(keys(path))
    if worker:
        collect(records, worker.resolve(strict=True), lines)
    tables = signatures(records)
    if not initial:
        for name, text in tables.items():
            if not worker or name == "decisions.sha256":
                require((HERE / name).read_bytes() == text.encode(), "mismatch " + name)
    data, times = verify(
        lines,
        *(gzip.decompress((records / f).read_bytes()).decode("ascii") for f in FILES),
    )
    tables.update(Report().summarize(data, times))
    if output:
        output.mkdir(parents=True, exist_ok=False)
        for name, text in tables.items():
            (output / name).write_bytes(text.encode())
    else:
        for name, text in tables.items():
            require((HERE / name).read_bytes() == text.encode(), "changed " + name)
    print(
        "verified", len(data), "paired settings", len(tables), "tables and inventories"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--source", action="store_true")
    parser.add_argument(
        "--initial", type=Path, help="first archive review with committed salt"
    )
    parser.add_argument("--worker", type=Path)
    parser.add_argument(
        "--fresh", type=Path, help="new directory for independently priced tables"
    )
    cli = parser.parse_args()
    if bool(cli.worker or cli.initial) != bool(cli.fresh) or (
        cli.initial and cli.worker
    ):
        parser.error("use --fresh with either --worker or --initial")
    review(cli.records, cli.worker, cli.fresh, cli.initial, cli.source)
