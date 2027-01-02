"""Recompute the paired wall times and verify both solver records."""

import argparse
import csv
import hashlib
import math
import random
import sys
from pathlib import Path
from statistics import fmean, median
from typing import NamedTuple

from build import seed
from reference import validate_outputs

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "compute/width/screening/permanent"
sys.path.insert(0, str(PRIOR))
import audit

HOSTS = {"hw1": "aarch64", "hw4": "x86_64"}
ARMS = "abcde"
CONTRASTS = ("bd", "ed", "ba", "bc")
HEADER = audit.HEADER[:13] + audit.HEADER[17:]
BUILDS = [
    "libarbolearn-prior.rlib",
    "libarbolearn_envs-prior.rlib",
    "libarbolearn_sampling.rlib",
    "libarbolearn_numerics.rlib",
    "libarbolearn_mdp.rlib",
    "libarbolearn-base.rlib",
    "libarbolearn_envs-base.rlib",
    "clock",
    "differential",
]
require = audit.require


class Comparison(NamedTuple):
    mean: float
    control: float
    worst: float


def prefer_revision(before, after):
    """Apply the correction criteria to unrounded ratios on both hosts."""
    require(before.keys() == after.keys() == HOSTS.keys(), "missing comparison")
    controls = [row.control for table in (before, after) for row in table.values()]
    return (
        all(0.95 <= r <= 1.05 for r in controls)
        and all(r.mean < 1.02 and r.worst <= 1.20 for r in after.values())
        and before["hw1"].mean - after["hw1"].mean >= 0.03
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path):
    rows = path.read_text().splitlines()
    files = {}
    for line in rows:
        value, name = line.split("  ", 1)
        require(name not in files and len(bytes.fromhex(value)) == 32, line)
        files[name] = value
    return files


def check_build(folder, panel):
    arch, compiler = (folder / "toolchain.txt").read_text().splitlines()
    require(arch == HOSTS[folder.name] and compiler.startswith("rustc "), arch)
    programs = manifest(folder / "programs.sha256")
    for name in ("toolchain.txt", "build.tsv", "inputs.sha256"):
        require(programs.pop(name) == digest(folder / name), name)
    inputs = manifest(folder / "inputs.sha256")
    packets = manifest(HERE / "packets.sha256")
    require(
        digest(folder / "inputs.sha256") == packets[f"packet{panel}/inputs.sha256"],
        "packet differs",
    )
    require(programs.pop("build.py") == inputs["build.py"], "driver")
    require(programs.keys() == {"clock", "differential"}, "executables")
    inventory = {
        name.removeprefix("new/"): value
        for name, value in inputs.items()
        if name.startswith("new/")
    }
    for name in ("build.py", "protocol.md"):
        inventory[f"crates/bench/compare/partition/{name}"] = inputs[name]
    inventory["crates/bench/measurements/mdp-screening.sha256"] = inputs[
        "old/sources.sha256"
    ]
    listing = HERE.parents[1] / "measurements/partition.sha256"
    expected = manifest(listing)
    if panel == 0:
        expected.update(manifest(HERE / "initial.sha256"))
    require(inventory == expected, "collector inventory")
    require(
        (folder / "differential.txt").read_text()
        == "directed cases and 4032 differential solves agree\n",
        "solver check",
    )
    with (folder / "build.tsv").open() as raw:
        rows = csv.reader(raw, delimiter="\t")
        require(next(rows) == ["file", "ns", "bytes"], "build header")
        cost = []
        for name, (file, ns, size) in zip(BUILDS, rows, strict=True):
            require(name == file and int(ns) > 0 and int(size) > 0, name)
            cost.append(int(ns))
    return compiler, [sum(cost[:2]), sum(cost[2:7]), sum(cost[7:])]


def timings(words, layouts, repeats):
    samples = {key: [] for key in ARMS}
    schedule = "".join(group + group[::-1] for group in layouts[:5])
    for key, word in zip(schedule, words.split(","), strict=True):
        ns = int(word)
        require(ns > 0, "invalid time")
        samples[key].append(ns)
    require(all(len(row) == 10 for row in samples.values()), "rotation")
    return {key: median(row) / repeats for key, row in samples.items()}


def read(folder, panel):
    seeds = {("ab"[panel], i): seed(panel, i) for i in range(16)}
    cases = {case: [] for case in audit.CASES}
    groups = [{} for _ in seeds]
    with (folder / "solves.tsv").open() as raw:
        rows = csv.reader(raw, delimiter="\t")
        require(next(rows) == HEADER, "timing header")
        for item, row in zip(audit.schedule(seeds, False), rows, strict=True):
            code, index, value, order, case, layouts = item
            repeats = 1
            if case in ("dispatch", "thin", "fresh", "even"):
                repeats = 8
            if case in ("loose", "two", "late", "cutoff"):
                repeats = 16
            expected = (code, index, value, order, case, repeats, layouts[0])
            require(
                len(row) == len(HEADER) and row[:7] == list(map(str, expected)),
                expected,
            )
            observations, states, legal, terms, sweeps = map(int, row[7:12])
            live = audit.check_values(states, *row[12:15])
            require(
                observations >= 0 and 0 < live <= legal <= terms and sweeps > 0, case
            )
            require(len(cases[case]) == index and case not in groups[index], expected)
            groups[index][case] = row[:-1]
            cases[case].append(timings(row[-1], layouts, repeats))
    validate_outputs(groups, audit.stream, require)
    return cases


def averages(cases):
    means = {}
    for x, y in CONTRASTS:
        means[x + y] = [
            fmean(math.log(row[x] / row[y]) for row in group)
            for group in zip(*cases.values(), strict=True)
        ]
    return means


def estimate(logs):
    require(len(logs) == 16, "seed count")
    rng = random.Random(45701)
    draws = sorted(fmean(rng.choices(logs, k=16)) for _ in range(20000))
    return tuple(map(math.exp, (fmean(logs), draws[499], draws[19499])))


def show(interval):
    return "{:.4f} [{:.4f}, {:.4f}]".format(*interval)


def host(folder, panel, results):
    compiler, build = check_build(folder, panel)
    cases = read(folder, panel)
    overall = {key: estimate(row) for key, row in averages(cases).items()}
    ratios = {
        name: {k: math.exp(fmean(v)) for k, v in averages({name: rows}).items()}
        for name, rows in cases.items()
    }
    worst = max(cases, key=lambda name: ratios[name]["bd"])
    results[folder.name] = Comparison(
        overall["bd"][0], overall["ed"][0], ratios[worst]["bd"]
    )
    alarms = [name for name in cases if ratios[name]["bd"] > 1.20]
    if overall["bd"][0] > 1.10:
        alarms.append("overall")
    if not 0.95 <= overall["ed"][0] <= 1.05:
        alarms.append("control")
    yield f"## {folder.name.upper()}"
    yield ""
    yield (
        f"The build for `{HOSTS[folder.name]}` used `{compiler}`. "
        "The former libraries took {:.3f} s to compile, the split libraries {:.3f} s"
        " and the two drivers {:.3f} s.".format(*(ns / 1e9 for ns in build))
    )
    yield ""
    yield "| Default / Former | Control / Former | Default / Dense | Default / One Step |"
    yield "|---:|---:|---:|---:|"
    yield "| " + " | ".join(show(overall[key]) for key in CONTRASTS) + " |"
    yield ""
    worst_case = f"The largest default to former ratio was {ratios[worst]['bd']:.4f} on `{worst}`."
    if alarms:
        yield worst_case + " Review the following results — " + ", ".join(alarms) + "."
    else:
        yield worst_case + " All diagnostic thresholds held."
    yield ""
    yield "| Case | A Time | B Time | C Time | D Time | E Time | B/D | E/D | B/A | B/C |"
    yield "|---|" + "---:|" * 9
    for name, rows in sorted(cases.items()):
        times = [median(row[key] for row in rows) / 1000 for key in ARMS]
        cells = [name, *(f"{value:.3f}" for value in times)]
        cells.extend(f"{ratios[name][key]:.4f}" for key in CONTRASTS)
        yield "| " + " | ".join(cells) + " |"
    yield ""


def render(root, panel):
    if panel == 0:
        for name, checksum in manifest(HERE / "initial.sha256").items():
            require(digest(root.parent / "initial" / name) == checksum, name)
        inventory = HERE.parents[1] / "measurements"
        prior = manifest(inventory / "mdp-screening.sha256")
        for name, checksum in manifest(inventory / "partition.sha256").items():
            if name.endswith(".rs") and prior.get(name) != checksum:
                require(digest(root.parent / "split" / name) == checksum, name)
    left, right = (root / name for name in HOSTS)
    require(digest(left / "inputs.sha256") == digest(right / "inputs.sha256"), "inputs")
    compilers = [
        (p / "toolchain.txt").read_text().splitlines()[1] for p in (left, right)
    ]
    require(compilers[0] == compilers[1], "compiler version")
    with (left / "solves.tsv").open() as a, (right / "solves.tsv").open() as b:
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            require(x.rsplit("\t", 1)[0] == y.rsplit("\t", 1)[0], f"host mismatch {i}")
    lines = [
        f"# Cost of the Crate Split on Panel {panel}",
        "",
        (
            "The [protocol](protocol.md) defines the paired comparisons. "
            "A scans every action. B uses the split default. C screens one sweep at a time. "
            "D and E call the former default. Smaller ratios favor the numerator. "
            "Times in microseconds give the median across seeds of the median per solve within a seed. "
            "Ratios average paired log times before exponentiation. "
            "Brackets give 95% intervals from resampling complete seeds. "
            "Both builds ran on HW4. Only execution took place on the named host."
        ),
        "",
    ]
    results = {}
    for name in HOSTS:
        lines.extend(host(root / name, panel, results))
    return "\n".join(lines), results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("--check", action="store_true")
    options = cli.parse_args()
    panels = []
    for panel, filename in enumerate(("initial.md", "matrix.md")):
        matrix, panel_results = render(options.records / f"panel{panel}", panel)
        panels.append(panel_results)
        if panel == 1:
            choice = "revised" if prefer_revision(*panels) else "initial"
            matrix += (
                f"\nThe [decision rule](correction.md) favors the {choice} loop.\n"
            )
        if options.check:
            require(matrix == (HERE / filename).read_text(), f"{filename} differs")
            print(
                f"Panel {panel} matches on both architectures across 768 timing groups."
            )
        else:
            (HERE / filename).write_text(matrix)
