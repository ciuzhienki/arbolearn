"""Choose between grouping adjacent requests and indexing all first occurrences."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# isort: split
import build
from capture import require

STAGES = ("adj", "map", "current")
SCHEDULE = ("adj", "map", "map", "adj", "map", "adj", "adj", "map")


def jobs():
    for i, label in enumerate(SCHEDULE, 1):
        yield label, Path(label) / f"p{i}.tsv"
    for i in range(1, 5):
        yield "current", Path("current") / f"p{i}.tsv"


def collect(work):
    """Repeat the development comparison on an independent Linux CPU run."""
    work.mkdir(parents=True)
    for name in STAGES:
        (work / name).mkdir()
    original, final = build.pair(work / "pair")
    flags = ["rustc", *build.FLAGS]
    features = ['--cfg=feature="vector-tanh"']
    core = work / "libarbolearn.rlib"
    rlib = [*flags, "--crate-type=rlib"]
    subprocess.run(
        [
            *rlib,
            "--crate-name=arbolearn",
            *build.FEATURES,
            build.ROOT / "src/lib.rs",
            "-o",
            core,
        ],
        check=True,
    )
    device = [*rlib, *features, "--extern", f"arbolearn={core}"]
    base = work / "libarbolearn_device.rlib"
    subprocess.run(
        [*device, "--crate-name=arbolearn_device", original / "lib.rs", "-o", base],
        check=True,
    )
    for label in STAGES:
        path = work / label
        if label == "current":
            source = final
        else:
            source = path / build.DEVICE
            shutil.copytree(original, source)
            subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-p1"],
                input=(HERE / f"{label}.patch").read_bytes(),
                cwd=path,
                check=True,
            )
        library = path / "libcandidate.rlib"
        subprocess.run(
            [*device, "--crate-name=candidate", source / "lib.rs", "-o", library],
            check=True,
        )
        subprocess.run(
            [
                *flags,
                f"-Ldependency={work}",
                "--extern",
                f"original={base}",
                "--extern",
                f"changed={library}",
                HERE / "sample.rs",
                "-o",
                path / "screen",
            ],
            check=True,
        )
    for label, name in jobs():
        with (work / name).open("xb") as log:
            subprocess.run([work / label / "screen"], check=True, stdout=log)


def analyze(records):
    data = defaultdict(list)
    for label, path in jobs():
        rows = (records / path).read_text().splitlines()
        grid = [
            (n, a, b, k)
            for n, a in [(12, 5), (48, 21)]
            for b in (2, 24)
            for k in range(6)
        ]
        for row, key in zip(rows, grid, strict=True):
            *fields, old, new, r = row.split()
            require(
                tuple(map(int, fields)) == key
                and float(old) > 0
                and float(new) > 0
                and float(new) / float(old) == float(r),
                "development row",
            )
            data[label, key].append(float(r))
    output = ["variant\tall\tcontrol\tslowest\tselected"]
    values = {}
    for label in STAGES:
        cells = {k: geometric_mean(v) for (name, k), v in data.items() if name == label}
        values[label] = (
            geometric_mean(cells.values()),
            geometric_mean(v for k, v in cells.items() if k[3] >= 4),
            max(cells.values()),
        )
    passing = [k for k in STAGES[:2] if values[k][1] <= 1.1]
    require(passing, "no sharing candidate")
    winner = min(passing, key=lambda k: values[k][0])
    if "adj" in passing and values["adj"][0] <= values[winner][0] + 0.02:
        winner = "adj"
    for label, triple in values.items():
        chosen = "-" if label == "current" else str(int(label == winner))
        output.append("\t".join([label, *(format(v, ".8g") for v in triple), chosen]))
    return ("\n".join(output) + "\n").encode()


def review(records):
    listing = "".join(
        f"{hashlib.sha256((records / path).read_bytes()).hexdigest()}  {path}\n"
        for path in sorted(p for _, p in jobs())
    )
    require(
        listing.encode() == (HERE / "records.sha256").read_bytes(), "development inputs"
    )
    require(
        analyze(records) == (HERE / "choice.tsv").read_bytes(), "development choice"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    select = cli.add_mutually_exclusive_group(required=True)
    select.add_argument("--work", type=Path)
    select.add_argument("--records", type=Path)
    args = cli.parse_args()
    if args.work:
        collect(args.work.resolve())
        print(analyze(args.work).decode(), end="")
    else:
        review(args.records)
