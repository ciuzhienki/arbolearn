"""Build an isolated CPU probe. Use the library from compute-spread."""

import argparse
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPREAD = HERE.parent / "spread"
sys.path[:0] = [str(SPREAD), str(HERE.parent / "propagation")]
from build import DEVICE, ROOT, inputs, require, signature
from slate import CASES, panel, secrets

BASE = "44d2e6534c1e87a18bf5c8995353c5a9b6d0f4b78e6129444bb3876b9d76e274"
INSPECT = """
impl Forest {
    pub fn inspect(&self) -> Vec<[usize; 10]> {
        let mut out = Vec::new();
        for block in &self.blocks {
            crate::kernel::topology::inspect(
                &block.header, &block.tree, &block.expanded, &mut out,
            );
        }
        out
    }
}
"""


def stage(destination):
    sources = inputs()
    require(signature(ROOT, sources) == BASE, "use the compute-spread sources")
    destination.mkdir(parents=True)
    for p in sources:
        (destination / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / p, destination / p)
    require(signature(destination, sources) == BASE, "source copy mismatch")
    return destination / DEVICE


def build(work):
    src = stage(work / "src")
    with (src / "kernel.rs").open("a") as stream:
        stream.write("\npub(crate) mod topology;\n")
    with (src / "forest.rs").open("a") as stream:
        stream.write(INSPECT)
    shutil.copyfile(HERE / "topology.rs", src / "kernel/topology.rs")
    shutil.copyfile(HERE / "cpu.rs", work / "cpu.rs")
    shutil.copyfile(SPREAD / "driver/tasks.rs", work / "tasks.rs")

    def rust(*args):
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "-Copt-level=1",
                "-Ccodegen-units=4",
                "-Coverflow-checks=yes",
                *args,
            ],
            cwd=work,
            check=True,
        )

    features = [
        arg for f in ("rl", "search", "learning") for arg in ("--cfg", f'feature="{f}"')
    ]
    base = ("--extern", "arbolearn=libarbolearn.rlib")
    rust("--crate-type=rlib", "--crate-name=arbolearn", *features, "src/src/lib.rs")
    rust("--crate-type=rlib", "--crate-name=arbolearn_device", *base, src / "lib.rs")
    rust(
        *base,
        "--extern",
        "arbolearn_device=libarbolearn_device.rlib",
        "-Dwarnings",
        "cpu.rs",
    )


def run(work):
    key = secrets(SPREAD / "reveal.txt")["validation"]
    jobs = [j for j in panel(key, 3) if j.shape[-1] != "one"]
    text = "".join(j.line() for j in jobs)
    output = subprocess.check_output([work / "cpu"], input=text, text=True)
    rows = defaultdict(list)
    for line in output.splitlines():
        name, *fields = line.split("\t")
        require(len(fields) == 10, "missing counter")
        rows[name].append(list(map(int, fields)))
    require(list(rows) == [job.name for job in jobs], "missing request")
    with (work / "counts.tsv").open("x") as stream:
        stream.write(output)
    print(
        "case\trows\tactions\tserial\theight\twriters\tone\tfour\teight\twarp\tall\tsteps"
    )
    for name, (n, a, _, _, pattern) in CASES.items():
        if pattern == "one":
            continue
        groups = [rows[f"{i:02d}-{name}"] for i in range(3)]
        require(all(len(group) == n for group in groups), "missing row")
        totals = [sum(max(r[j] for r in g) for g in groups) for j in range(7)]
        work = [sum(r[j] for g in groups for r in g) for j in (0, 6)]
        print(name, n, a, *totals, *work, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    folder = args.work.resolve()
    build(folder)
    run(folder)
