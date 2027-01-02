"""Build both search libraries in isolation and record the fixed comparison."""

import argparse
import gzip
import os
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

from cases import panel

HERE = Path(__file__).resolve().parent


def manifest(name):
    return {
        path: h
        for h, path in (
            line.split("  ") for line in (HERE / name).read_text().splitlines()
        )
    }


def checked(root, expected):
    for path, h in expected.items():
        data = (root / path).read_bytes()
        if sha256(data).hexdigest() != h:
            raise ValueError(f"source mismatch: {path}")
        yield path, data


def build(where, expected):
    flags = ["rustc", "--edition=2024", "-Cdebug-assertions=no", "-Cdebuginfo=0"]
    lib = "libarbolearn.rlib"
    subprocess.run(
        [
            *flags,
            "--crate-type=rlib",
            "--crate-name=arbolearn",
            "--cfg",
            'feature="search"',
            f"--emit=dep-info=lib.d,link={lib}",
            "src/lib.rs",
        ],
        check=True,
        cwd=where,
    )
    sources = (where / "lib.d").read_text().splitlines()[0].split()[1:]
    if set(sources) | {"src/_testing/dots.rs"} != set(expected):
        raise ValueError("compiled module list changed")
    subprocess.run(
        [*flags, "--extern", f"arbolearn={lib}", "worker.rs", "-o", "worker"],
        check=True,
        cwd=where,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.source.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"expected an empty directory: {out}")
    list(checked(HERE, manifest("source.sha256")))
    revised, changes = manifest("inputs.sha256"), manifest("before.sha256")
    patch = root / "bench/measurements/sum.patch"
    cases = list(panel())
    data = "".join(c.line() + "\n" for c in cases).encode()
    assert len(cases) == 888
    with tempfile.TemporaryDirectory(dir=out) as folder:
        base = Path(folder)
        for variant in ("before", "after"):
            work = base / variant
            for path, contents in checked(root, revised):
                dest = work / path
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(contents)
            expected = revised
            if variant == "before":
                # Do not let Git ascend into the caller's working tree.
                env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
                env["GIT_CEILING_DIRECTORIES"] = str(base)
                subprocess.run(
                    [
                        "git",
                        "apply",
                        "--reverse",
                        *(f"--include={p}" for p in changes),
                        str(patch),
                    ],
                    cwd=work,
                    env=env,
                    check=True,
                )
                expected = revised | changes
            list(checked(work, expected))
            (work / "worker.rs").write_bytes((HERE / "worker.rs").read_bytes())
            build(work, expected)
            raw = subprocess.check_output([work / "worker"], cwd=work, input=data)
            if len(raw.splitlines()) != 8 * len(cases) + 1:
                raise ValueError("incomplete collection")
            with (
                (out / f"{variant}.tsv.gz").open("xb") as f,
                gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as dst,
            ):
                dst.write(raw)
            print(variant, sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
