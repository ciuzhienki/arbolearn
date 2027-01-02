# usage: python3 -BS prepare.py DIRECTORY [--source MEASURED_ROOT]
"""Stage only the observed replay fields next to the unchanged CPU learner."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR.parent))

from records import digest, require, verify

OBSERVATIONS = """
impl Problem {
    pub(crate) fn observed_samples(&self) -> impl Iterator<Item=(usize,usize,usize,f32,f32)> + '_ {
        self.samples.iter().map(|row| (row.state,row.action,row.next,row.reward,row.discount))
    }
}
"""
MEMORY = """
impl Average {
    pub(super) fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.model.capacity() * size_of::<f64>()
            + self.menus.capacity() * size_of::<usize>()
            + self.order.capacity()
            + self.gaps.capacity() * size_of::<[f64;2]>()
    }
}
"""


def sha(value):
    return hashlib.sha256(value).hexdigest()


def load(root):
    original = root / "crates/bench/compare/compute/stream/build.py"
    require(
        digest(original) == digest(DIR.parent / "build.py"), "different build adapter"
    )
    spec = importlib.util.spec_from_file_location("measured_cpu", original)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    return build


def inputs(build):
    base = build.fingerprint()
    require(
        sha(base) == (DIR.parent / "worker.sha256").read_text().split()[0],
        "wrong CPU input tree, export the measured source first",
    )
    extras = {
        "q_control/problem.rs": (build.BURN / "bench/q_control/problem.rs").read_bytes()
        + OBSERVATIONS.encode(),
        "stream/average.rs": build.AVERAGE.read_bytes() + MEMORY.encode(),
        "stream/mod.rs": (build.HERE / "mod.rs").read_bytes()
        + b'\n#[path="choice/mod.rs"]\nmod choice;\n',
        "stream/choice/mod.rs": (DIR / "worker.rs").read_bytes(),
        "stream/choice/selector.rs": (DIR / "selector.rs").read_bytes(),
    }
    additions = [f"{sha(data)}  staged/bench/{name}\n" for name, data in extras.items()]
    additions.append(
        f"{digest(DIR / 'prepare.py')}  crates/bench/compare/compute/stream/choice/prepare.py\n"
    )
    return base + "".join(additions).encode(), extras


def prepare(directory, root):
    verify(DIR.parent / "collector.sha256", DIR.parent)
    build = load(root)
    original, files = inputs(build)
    build.stage(directory)
    for name, data in files.items():
        path = directory / "bench" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    output = subprocess.check_output(
        [
            "cargo",
            "test",
            "--manifest-path",
            directory / "Cargo.toml",
            "--release",
            "--offline",
            "--locked",
            "--features",
            "cpu-fast,mlp-plan",
            "--example",
            "q_stream",
            "--no-run",
            "--message-format=json-render-diagnostics",
        ]
    )
    [worker] = [
        Path(row["executable"])
        for row in map(json.loads, output.splitlines())
        if row.get("executable") and row["target"]["name"] == "q_stream"
    ]
    require(
        inputs(build)[0] == original
        and all(
            (directory / "bench" / k).read_bytes() == data for k, data in files.items()
        ),
        "source changed during build",
    )
    (directory / "inputs.sha256").write_bytes(original)
    shutil.copy2(worker, directory / "worker")
    print(f"{sha(original)}  inputs.sha256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="python3 -BS prepare.py DIRECTORY [--source MEASURED_ROOT]",
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        default=DIR.parents[5],
        help="use an existing measured source copy",
    )
    args = parser.parse_args()
    prepare(args.directory.resolve(), args.source.resolve(strict=True))
