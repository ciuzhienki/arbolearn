"""Collect the four committed panels on one CPU without reading blind outcomes."""

import argparse
import gzip
import json
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import site_data as sd
from site_data import BUDGETS, FLAGS, HERE, METHODS, PANELS, digest, require


def check_profile(panel, stats, jobs):
    dev = panel == "development"
    n, first, other, matched = stats[0]
    require(
        n == jobs
        and first > 0
        and ((other == matched == 0) if dev else min(other, matched) > 0),
        "bad observation clocks",
    )
    require(
        len(stats) == 1 + len(BUDGETS) * (1 if dev else len(METHODS)), "clock length"
    )
    for designs, choosing, policies, planning, scoring in stats[1:]:
        require(
            (designs, policies) == ((25 * n, 150 * n) if dev else (n, n))
            and min(choosing, planning, scoring) > 0,
            "wrong count or time",
        )


def run(exe, path, panel, root, fixed, *, n=None):
    require((panel == "development") == (fixed is None), "different collection phase")
    args = [] if fixed is None else [str(i) for b in BUDGETS for i in fixed[b]]
    seeds = sd.text(job.seeds for job in sd.jobs(panel, root, n))
    start = time.perf_counter()
    with path.open("xb") as stream:
        result = subprocess.run(
            [exe, *args],
            input=seeds.encode(),
            stdout=stream,
            stderr=subprocess.PIPE,
            check=False,
        )
    worker = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    stats = [list(map(int, line.split())) for line in result.stderr.splitlines()]
    check_profile(panel, stats, 2 * (PANELS[panel] if n is None else n))
    return worker, stats


def panel(folder, exe, name, root, fixed, *, n=None):
    start = time.perf_counter()
    raw = folder / f"{name}.bin"
    target = folder / f"{name}.bin.gz"
    worker, stats = run(exe, raw, name, root, fixed, n=n)
    fingerprint = digest(raw)
    with (
        raw.open("rb") as src,
        target.open("xb") as out,
        gzip.GzipFile(
            fileobj=out, filename="", mode="wb", compresslevel=2, mtime=0
        ) as dst,
    ):
        shutil.copyfileobj(src, dst)
    hashed = digest(target)
    elapsed = time.perf_counter() - start
    raw.unlink()
    print(
        f"{name} finished in {elapsed:.2f} seconds, payload {fingerprint}", flush=True
    )
    return {
        "worker": worker,
        "collection": elapsed,
        "components": stats,
        "compressed": hashed,
        "payload": fingerprint,
    }


def collect(folder):
    folder.mkdir(parents=True, exist_ok=True)
    require(not any(folder.iterdir()), "use an empty directory")
    roots = sd.roots()
    env = {
        "arch": platform.machine(),
        "system": platform.system(),
        "compiler": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "python": platform.python_version(),
        "workers": 1,
        "flags": FLAGS,
        "source_sha256": sd.fingerprint(),
        "seeds_sha256": digest(HERE / "seeds.tsv"),
        "panels": {},
    }
    fixed = None
    lock = folder / "selected.tsv"
    print("Source", env["source_sha256"], "seeds", env["seeds_sha256"], flush=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        exe = Path(tmp) / "sites"
        sd.build(exe)
        for name, root in roots.items():
            require(sd.fingerprint() == env["source_sha256"], "source drift")
            if fixed is not None:
                require(digest(lock) == env["fixed_sha256"], "choices changed")
            env["panels"][name] = panel(folder, exe, name, root, fixed)
            start = time.perf_counter()
            if name == "development":
                fixed, _, selection = sd.tune(sd.read(folder, name, root))
                with lock.open("x") as f:
                    f.write(selection)
                env["fixed_sha256"] = digest(lock)
                env["selection"] = time.perf_counter() - start
                print("Choices fixed", env["fixed_sha256"], flush=True)
            elif name == "validation":
                count = sum(1 for _ in sd.read(folder, name, root, fixed))
                require(count == 4 * PANELS[name], "incomplete validation")
                env["validation"] = time.perf_counter() - start
                print("Validation checks passed.", flush=True)
    require(
        sd.fingerprint() == env["source_sha256"]
        and digest(lock) == env["fixed_sha256"],
        "inputs changed",
    )
    with (folder / "environment.json").open("x") as f:
        json.dump(env, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    collect(args.records.resolve())
