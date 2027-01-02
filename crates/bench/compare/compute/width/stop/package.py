# usage: package.py --worker FILE --output DIRECTORY
"""Package only a worker, a launcher, two input lists, and their checksums."""

import argparse
import shutil
from pathlib import Path

import audit as a
import study
from plan import digest, require


def jobs(panel, salt, count):
    yield panel
    for index in range(count):
        yield "\t".join(
            [str(index), *(str(a.seed(salt, index, law)) for law in a.LAWS)]
        )


def package(worker, output, salts, count=a.N):
    require(worker.is_file() and worker.stat().st_size > 0, "missing worker")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(worker, output / "stop")
    (output / "stop").chmod(0o755)
    shutil.copyfile(a.HERE / "run.sh", output / "run.sh")
    for panel in a.PANELS:
        tasks = jobs(panel, salts[panel], count)
        (output / (panel + ".txt")).write_text("\n".join(tasks) + "\n")
    manifest = "".join(
        f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(output.iterdir())
    )
    (output / "package.sha256").write_text(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--salts", type=Path, default=a.HERE / "seeds.json")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    study.verify_manifest(a.HERE / "source.sha256", a.ROOT)
    if args.fresh:
        require((a.HERE / "records.sha256").is_file(), "registered study incomplete")
    else:
        lines = (a.HERE / "workers.sha256").read_text().splitlines()
        entries = {name: sha for sha, name in (line.split("  ") for line in lines)}
        require(
            set(entries) == {"arm/stop", "x86/stop", "source.sha256"}
            and len(lines) == 3,
            "worker inventory",
        )
        require(
            entries["source.sha256"] == digest((a.HERE / "source.sha256").read_bytes())
            and digest(args.worker.read_bytes())
            in {entries["arm/stop"], entries["x86/stop"]},
            "unregistered worker or source",
        )
    package(args.worker, args.output, a.salts(args.salts))
