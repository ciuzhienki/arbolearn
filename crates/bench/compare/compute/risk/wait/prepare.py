"""Build only the measured sources and verify the phase commitments."""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RISK = HERE.parent
PATHS = RISK / "paths"
sys.path.insert(0, str(PATHS))
import run as prior
from analysis import require

SELECT = {"development": 96, "validation": 96}
BLIND = {"blind1": 512, "blind2": 512}
OLD = (*prior.OLD, "paths")


def inventory():
    items = [
        HERE / x
        for x in [
            "protocol.md",
            "commitments.tsv",
            "allocate.rs",
            "trial.rs",
            "prepare.py",
            "report.py",
            "measure.py",
            "evidence.py",
            "tests/test_wait.py",
            "tests/price.rs",
        ]
    ]
    items.extend(
        PATHS / x
        for x in ("analysis.py", "run.py", "main.rs", "model.rs", "tests/planner.rs")
    )
    items.extend(RISK / x for x in ("task.rs", "score.rs", "forward.rs"))
    items.extend(RISK / d / "seeds.tsv" for d in OLD)
    items.extend(prior.ROOT / "src" / x for x in prior.RNG)
    return "".join(
        f"{prior.digest(f.read_bytes())}  {f.relative_to(prior.ROOT).as_posix()}\n"
        for f in sorted(items)
    )


def seeds(path, phases):
    old = {
        int(row.split()[1]) >> 18
        for d in OLD
        for row in (RISK / d / "seeds.tsv").read_text().splitlines()
    }
    seals = dict(
        line.split() for line in (HERE / "commitments.tsv").read_text().splitlines()
    )
    keys = {}
    for row in path.read_bytes().splitlines(keepends=True):
        label, number = row.decode().split()
        v = int(number)
        require(
            label not in keys and seals.get(label) == prior.digest(row), "wrong seed"
        )
        require(0 <= v < 2**64 and v >> 18 not in old, "seed overlap")
        keys[label] = v
        old.add(v >> 18)
    require(keys.keys() == phases.keys(), "phase count")
    return keys


def edit(text, before, after):
    require(text.count(before) == 1, f"source mismatch for {before}")
    return text.replace(before, after)


def build(tmp, tests=False):
    (tmp / "rng").mkdir()
    for f in prior.RNG:
        shutil.copyfile(prior.ROOT / "src" / f, tmp / f)
    for source in (
        RISK / "score.rs",
        PATHS / "tests/planner.rs",
        HERE / "tests/price.rs",
    ):
        shutil.copyfile(source, tmp / source.name)
    # Only the evaluators and generator interpret a negative level as a position shift.
    task = edit(
        (RISK / "task.rs").read_text(),
        "if a == 1 && s >= 15 { self.level } else { 0. }",
        """if a == 1 && (if self.level < 0. {s == 0 || s >= 16} else {s >= 15}) {
           self.level.abs()
        } else {0.}""",
    )
    (tmp / "task.rs").write_text(task)
    fwd = edit((RISK / "forward.rs").read_text(), "fn forward(", "pub fn forward(")
    (tmp / "forward.rs").write_text(
        edit(
            fwd,
            "if s < 15 { 0. } else { p }",
            "if p < 0. && matches!(s,0|16|17) {-p} else if p>0.&&s>=15 {p} else {0.}",
        )
    )
    prefix = (PATHS / "main.rs").read_text().split("fn measure(")[0]
    prefix = edit(prefix, "mod model;", "#[allow(dead_code)]\nmod model;")
    prefix = edit(prefix, "Plan, fit, route", "Plan, route")
    prefix = edit(
        prefix,
        "fn bank(i: usize, seed: u64)",
        "fn bank(i: usize, seed: u64, width: usize)",
    )
    prefix = edit(
        prefix,
        "match i % 5 {",
        "match i % width {\n5=>{let mut law=Law::draw(3,&mut r);law.level = -law.level;law},",
    )
    (tmp / "main.rs").write_text(prefix + (HERE / "trial.rs").read_text())
    (tmp / "model.rs").write_text(
        (PATHS / "model.rs").read_text()
        + (HERE / "allocate.rs").read_text()
        + '\n#[cfg(test)]\n#[path="price.rs"]\nmod price;\n'
    )
    exe = tmp / "trial"
    options = ["--test"] if tests else ["-Copt-level=3", "-Ccodegen-units=1"]
    subprocess.run(
        ["rustc", "--edition=2024", "-Dwarnings", *options, tmp / "main.rs", "-o", exe],
        check=True,
    )
    return exe
