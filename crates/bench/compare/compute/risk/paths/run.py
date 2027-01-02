"""Collect, replay, or independently check the paired calibration study."""

import argparse
import hashlib
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE))

from analysis import decode, require, summarize, table, tune

SELECT = {"development": 96, "validation": 96}
BLIND = {"blind1": 512, "blind2": 512}
OLD = [".", "reuse", "minimum", "suffix", "commitment", "execution", "budget", "refit"]
RNG = ("rng.rs", "rng/_quantile.rs", "rng/_stratified.rs")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inventory():
    files = [
        HERE / f
        for f in [
            "main.rs",
            "model.rs",
            "analysis.py",
            "run.py",
            "protocol.md",
            "commitments.tsv",
            "tests/test_paths.py",
            "tests/planner.rs",
        ]
    ]
    files += [HERE.parent / f for f in ("task.rs", "score.rs", "forward.rs")]
    files += [ROOT / "src" / f for f in RNG]
    files += [HERE.parent / d / "seeds.tsv" for d in OLD]
    return "".join(
        f"{digest(f.read_bytes())}  {f.relative_to(ROOT).as_posix()}\n"
        for f in sorted(files)
    )


def build(tmp, tests=False):
    (tmp / "rng").mkdir()
    for f in RNG:
        shutil.copyfile(ROOT / "src" / f, tmp / f)
    for f in ("task.rs", "score.rs"):
        shutil.copyfile(HERE.parent / f, tmp / f)
    for f in ("main.rs", "model.rs"):
        shutil.copyfile(HERE / f, tmp / f)
    shutil.copyfile(HERE / "tests/planner.rs", tmp / "planner.rs")
    code = (
        (HERE.parent / "forward.rs")
        .read_text()
        .replace("fn forward(", "pub fn forward(")
    )
    (tmp / "forward.rs").write_text(code)
    target = tmp / "trial"
    flags = ["--test"] if tests else ["-Copt-level=3", "-Ccodegen-units=1"]
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            *flags,
            tmp / "main.rs",
            "-o",
            target,
        ],
        check=True,
    )
    return target


def seeds(path, phases):
    checked = {
        int(row.split()[1]) >> 18
        for d in OLD
        for row in (HERE.parent / d / "seeds.tsv").read_text().splitlines()
    }
    seals = dict(r.split() for r in (HERE / "commitments.tsv").read_text().splitlines())
    keys = {}
    for line in path.read_bytes().splitlines(keepends=True):
        phase, num = line.decode().split()
        require(
            phase not in keys and seals.get(phase) == digest(line), "incorrect seed"
        )
        value = int(num)
        require(0 <= value < 2**64 and value >> 18 not in checked, "overlapping seeds")
        checked.add(value >> 18)
        keys[phase] = value
    require(keys.keys() == phases.keys(), "missing phase")
    return keys


def archive(folder):
    names = sorted(
        f"{phase}.{ext}" for phase in SELECT | BLIND for ext in ("txt.xz", "ns")
    )
    require(
        sorted(f.name for f in folder.iterdir()) == names, "missing or extra records"
    )
    return "".join(f"{digest((folder / f).read_bytes())}  {f}\n" for f in names)


def trial(args, work):
    source = (HERE / "source.sha256").read_text()
    require(source == inventory(), "changed source")
    folder, stage = args.records, args.phase
    keys = seeds(args.seeds, SELECT if stage == "select" else SELECT | BLIND)
    if stage == "review":
        require(
            archive(folder) == (HERE / "records.sha256").read_text(), "changed records"
        )
    else:
        folder.mkdir(parents=True, exist_ok=True)
    exe = build(work)
    costs = [["phase", "tasks", "physical", "calls", "shared_ns"]]

    def collect(phase, n, config):
        raw = folder / f"{phase}.txt.xz"
        logs = folder / f"{phase}.ns"
        cmd = [exe, str(keys[phase]), str(n), config]
        if stage == "review" or (stage == "blind" and phase in SELECT):
            text = lzma.decompress(raw.read_bytes())
        else:
            start = perf_counter_ns()
            text = subprocess.check_output([*cmd, "generate"])
            elapsed = perf_counter_ns() - start
            with raw.open("xb") as f:
                f.write(lzma.compress(text, preset=1))
            with logs.open("x") as f:
                f.write(f"{elapsed}\n")
        data, banks = decode(text, n, config)
        check = subprocess.check_output([*cmd, "replay"], input=banks)
        require(check == text, "evidence replay mismatch")
        shared = [
            rows
            for (_, label), rows in data.items()
            if label not in ("RawU", "RawA", "SU", "SA")
        ]
        costs.append(
            (
                phase,
                n * 5,
                n * 8 * (148 * 2 + 54 * 3),
                sum(r.calls for rows in shared for r in rows),
                int(logs.read_text()),
            )
        )
        return data

    config, chosen = tune(*(collect(k, n, "select") for k, n in SELECT.items()))
    if stage == "select":
        print(chosen, end="")
        return
    require(
        chosen == (HERE / "selection.tsv").read_text()
        and (HERE / "selection.sha256").read_text()
        == f"{digest(chosen.encode())}  selection.tsv\n",
        "selection lock",
    )
    out = summarize(*(collect(k, n, config) for k, n in BLIND.items()))
    out["costs.tsv"] = table(costs)
    require(inventory() == source, "source changed")
    if stage == "blind":
        out["records.sha256"] = archive(folder)
        args.export.mkdir(parents=True, exist_ok=True)
        for k, s in out.items():
            with (args.export / k).open("x") as f:
                f.write(s)
    else:
        for k, s in out.items():
            expected = (HERE / k).read_text()
            if stage == "repeat" and k == "costs.tsv":

                def deterministic(text):
                    return [line.rsplit("\t", 1)[0] for line in text.splitlines()]

                expected, s = map(deterministic, (expected, s))
            require(s == expected, f"changed {k}")
        print("Verified banks, plans, support, paired gates, and outcome tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("select", "blind", "review", "repeat"), default="review"
    )
    parser.add_argument("--seeds", type=Path, default=HERE / "seeds.tsv")
    parser.add_argument("--export", type=Path)
    opts = parser.parse_args()
    require(
        bool(opts.export) == (opts.phase == "blind"),
        "export only during first blind analysis",
    )
    os.environ["RUST_TEST_THREADS"] = "1"
    with TemporaryDirectory() as tmp:
        trial(opts, Path(tmp))
