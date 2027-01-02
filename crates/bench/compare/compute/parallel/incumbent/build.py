"""Build an isolated worker using the locked Axis traversal and pricing arithmetic."""

import argparse
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

from start import BASE, verify_dependencies

HERE = Path(__file__).resolve().parent
FLAGS = (
    "--edition",
    "2024",
    "-Copt-level=3",
    "-Coverflow-checks=yes",
    "-Cstrip=symbols",
    "-Dwarnings",
)


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)


def assemble():
    verify_dependencies()
    old = (BASE / "worker.rs").read_text()
    core = old[: old.index("fn half_layer(")]
    core = edit(core, "#[cfg(test)]\nmod tests;", "")
    core = edit(core, "const LIMITS: [usize; 3] = [32, 256, usize::MAX];", "")
    core = edit(
        core,
        "    budget: usize,",
        "    budget: usize,\n    rule: usize,\n    hint: Option<(i64, i64)>,",
    )
    core = edit(
        core,
        "let sums = remaining(plan, prices);",
        """let mut extra = Extra::default();
    let mut choices = [[0u8; 18]; 2];
    let sums = if rule == WARM {
        marked(plan, prices, &mut choices)
    } else {
        remaining(plan, prices)
    };""",
    )
    core = edit(
        core,
        "let mut best = (initial.gain, initial.path);",
        """let mut best = hint.unwrap_or((initial.gain, initial.path));
    improve(plan, rule, &order, &mut choices, &mut best, &mut extra);
    let start = best;""",
    )
    core = edit(
        core,
        "work.report(price, scans, raw, best, upper)",
        """let mut row = work.report(price, scans, raw, best, upper);
    row.extend([start.0, start.1]);
    row.extend(extra.stats);
    row.extend(if N == 4 { prices[N-1] } else { [0, 0] });
    row""",
    )
    return core + (HERE / "worker.rs").read_text()


def build(worker, arm=False):
    worker = worker.absolute()
    worker.parent.mkdir(parents=True, exist_ok=True)
    if worker.exists() or worker.is_symlink():
        raise ValueError("existing worker")
    with tempfile.TemporaryDirectory(dir=worker.parent) as temp:
        root = Path(temp)
        (root / "merged.rs").write_text(assemble())
        (root / "price.rs").write_bytes((BASE / "price.rs").read_bytes())
        flags = list(FLAGS)
        if arm:
            wrapper = root / "arm-link"
            wrapper.write_text(
                '#!/bin/sh\nexec zig cc -target aarch64-linux-gnu.2.31 "$@"\n'
            )
            wrapper.chmod(0o700)
            flags.extend(["--target=aarch64-unknown-linux-gnu", f"-Clinker={wrapper}"])
        flags.extend(
            f"--remap-path-prefix={path}=." for path in (root, Path.home(), Path.cwd())
        )
        command = ["rustc", *flags, "merged.rs", "-o", worker]
        print(shlex.join(str(x) for x in command))
        subprocess.run(
            command,
            check=True,
            cwd=root,
            env={**os.environ, "ZIG_LOCAL_CACHE_DIR": str(root / "cache")},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", required=True, type=Path)
    cli.add_argument("--arm", action="store_true")
    args = cli.parse_args()
    build(args.worker, args.arm)
