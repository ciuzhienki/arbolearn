"""Export only the measured worker inputs and check the complete source inventory."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
STUDY = HERE.relative_to(ROOT)
TRAINING = STUDY.parent
BURN = Path("crates/burn")
DEVICE = Path("crates/device")
ADAM = BURN / "src/_adam.rs"
SOURCE = {
    "development": "f52e1122e3da28a62d4f4d650b0147262168aac0565d624913e3fff8b3ddda5a",
    "validation": "1029ee52079411acbdbb5ecaaf64dc0a89dfecc3ca5f4e39b94537ef655da5a3",
    "confirmation": "4280b4795736c254e541bfebe0394c8134d94a17b4ded896894ab411db297813",
}
ORIGINAL = "9fd2f60752bf3f1d93a5b80e4d8a3bc16e4347fd20d41ff065c7b5b0ad1d9cc0"
WIDER = "d8b207f633b96c787d62593abf5405ea255a2238b417f32447c37e62845352ce"


def paths(phase):
    targets = {
        "example": "examples",
        "test": "tests",
        "bench": "benches",
        "bin": "src/bin",
    }
    for root in (
        ROOT,
        *(
            ROOT / "crates" / x
            for x in ("envs", "device", "validation", "burn")
        ),
    ):
        manifest = root / "Cargo.toml"
        yield manifest
        config = tomllib.loads(manifest.read_text())
        for group, folder in targets.items():
            for spec in config.get(group, []):
                default = f"{folder}/{spec['name']}.rs"
                yield Path(os.path.normpath(root / spec.get("path", default)))
        for suffix in ("*.rs", "*.cu"):
            yield from (root / "src").rglob(suffix)
    yield ROOT / BURN / "Cargo.lock"
    for suffix in ("*.rs", "*.cu"):
        yield from (ROOT / BURN / "bench").rglob(suffix)
    yield from (ROOT / TRAINING).glob("control*.py")
    yield HERE / "panel.py"
    if phase != "development":
        yield HERE / "screen.py"
    if phase == "confirmation":
        yield HERE / "confirm.py"
    for name in (
        "_isolated.py",
        "_regression/identity.py",
        "_regression/paired.py",
        "_timing.py",
        "_regression/__init__.py",
    ):
        yield ROOT / DEVICE / "bench" / name


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch(work, path, *, reverse, prefix=None):
    direction = ["-R"] if reverse else []
    if prefix:
        direction.append(f"--directory={prefix}")
    subprocess.run(
        ["git", "apply", "--whitespace=error-all", *direction, str(path.resolve())],
        env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(work.parent)),
        cwd=work,
        check=True,
    )


def export(work, phase, *, wider=False):
    check(not wider or phase == "confirmation", "use confirmation sources for accuracy")
    work = work.absolute()
    work.mkdir()
    sources = sorted({path.relative_to(ROOT) for path in paths(phase)})
    for name in sources:
        src = ROOT / name
        check(src.is_file() and src.resolve() == src, f"not a regular source: {name}")
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, work / name)
    parallel = HERE.parents[1] / "compute/parallel"
    sys.path.insert(0, str(parallel / "feedback/batch/guide"))
    from posterior_revision import GUIDE, restore

    added = restore(work)
    sources = set(sources).difference(added, {GUIDE})
    point = parallel / "point"
    for name in ("visits", "reader"):
        patch(work, point / f"{name}.patch", reverse=True)
    report = work / TRAINING / "control_report.py"
    if b"cuda_libs_peer_differences" in report.read_bytes():
        patch(work, HERE / "images.patch", reverse=True, prefix="crates")
    if b"adam-bias-f64" in (work / BURN / "Cargo.toml").read_bytes():
        patch(work, HERE / "option.patch", reverse=True)
    if sha(work / ADAM) == WIDER:
        patch(work, HERE / "wider.patch", reverse=True)
    check(sha(work / ADAM) == ORIGINAL, "unrecognized Adam implementation")
    sys.path.insert(0, str(ROOT))
    from scripts.measurement.relocation import restore_games

    sources = sorted(restore_games(ROOT, work, sources))
    # The example explicitly selected one-step screening when these workers were built. The full inventory below covers this edit too.
    example = work / "examples/model_based.rs"
    example.write_bytes(
        example.read_bytes().replace(
            b"    let mut solved = snapshot.value_iteration(",
            b"    // On long solves, a bound can skip rivals without changing the synchronous stopping rule.\n"
            b"    let mut solved = snapshot.screened_value_iteration(",
        )
    )

    def inventory():
        return "".join(f"{sha(work / name)}  {name}\n" for name in sources).encode()

    records = inventory()
    check(hashlib.sha256(records).hexdigest() == SOURCE[phase], "changed worker inputs")
    if wider:
        patch(work, HERE / "wider.patch", reverse=False)
        check(sha(work / ADAM) == WIDER, "unexpected precision change")
        records = inventory()
    (work / "sources.sha256").write_bytes(records)
    print(len(sources), hashlib.sha256(records).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--phase", choices=SOURCE, default="confirmation")
    cli.add_argument("--wider", action="store_true")
    args = cli.parse_args()
    export(args.destination, args.phase, wider=args.wider)
