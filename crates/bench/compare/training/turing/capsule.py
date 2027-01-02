"""Transfer a measured source tree using a public archive and a small exact overlay."""

import argparse
import hashlib
import io
import shutil
import tarfile
from pathlib import Path

# The public archive is an optional compression dictionary. Check every restored byte against the inventory pinned before running confirmation.
COMMIT = "9d84dd1fda7e7f64ac1ca2c509a434fbdc205d8c"
MANIFEST = "4280b4795736c254e541bfebe0394c8134d94a17b4ded896894ab411db297813"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest(directory):
    data = (directory / "sources.sha256").read_bytes()
    if sha(data) != MANIFEST:
        raise ValueError("unrecognized confirmation inventory")
    return {
        path: code
        for code, path in (line.split("  ") for line in data.decode().splitlines())
    }


def base(archive, entries):
    prefix = f"arbolearn-{COMMIT}/"
    with tarfile.open(archive, "r|gz") as source:
        for info in source:
            if not info.name.startswith(prefix):
                continue
            path = info.name[len(prefix) :]
            if path in entries and info.isfile():
                data = source.extractfile(info).read()
                if sha(data) == entries[path]:
                    yield path, data


def create(archive, source, out):
    expected = manifest(source)
    missing = set(expected).difference(name for name, _ in base(archive, expected))
    out.mkdir()
    shutil.copyfile(source / "sources.sha256", out / "sources.sha256")
    with tarfile.open(out / "extra.tgz", "w:gz") as tar:
        for name in sorted(missing):
            data = (source / name).read_bytes()
            if sha(data) != expected[name]:
                raise ValueError(f"changed input: {name}")
            item = tarfile.TarInfo(name)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    print("public", len(expected) - len(missing), "overlay", len(missing))


def restore(archive, source, out):
    expected = manifest(source)
    out.mkdir()

    def save(name, data):
        if expected.pop(name, None) != sha(data):
            raise ValueError(f"unexpected or modified input: {name}")
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)

    for name, data in base(archive, expected):
        save(name, data)
    with tarfile.open(source / "extra.tgz", "r|gz") as tar:
        for info in tar:
            if not info.isfile():
                raise ValueError("expected regular files")
            save(info.name, tar.extractfile(info).read())
    if expected:
        raise ValueError(f"missing {len(expected)} files")
    print("matched", MANIFEST)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["create", "restore"])
    cli.add_argument("archive", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run = create if args.action == "create" else restore
    run(args.archive, args.source, args.out)
