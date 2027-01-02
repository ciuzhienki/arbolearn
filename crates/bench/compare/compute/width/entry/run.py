"""Offline development and validation screen for widening to three candidates."""

import argparse
import hashlib
import math
import os
import subprocess
from bisect import bisect_right
from pathlib import Path
from statistics import fmean, stdev
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
NATIVE = ("k2", "k3", "k4", "k8", "native", "adaptive")
FIXED = ("w2", "w3", "w4", "w8", "s3", "s4")
TASKS = ("stock", "transit")
# Openings, selected fixed method, mean regrets in table order, and paired differences with their standard errors. All regret quantities use millionths.
SCREEN = {
    ("stock", 32): (
        263,
        "w4",
        (11042, 11017, 11168, 11077, 10767, 9329),
        (24, 113, 1438, 521),
    ),
    ("stock", 64): (
        372,
        "w8",
        (11087, 10994, 11168, 11077, 10594, 9329),
        (94, 240, 1265, 512),
    ),
    ("transit", 32): (
        512,
        "s3",
        (22620, 22509, 22620, 25329, 20274, 20121),
        (111, 876, 153, 1460),
    ),
    ("transit", 64): (
        242,
        "w8",
        (23267, 22730, 24018, 25329, 21039, 20121),
        (537, 864, 918, 1584),
    ),
}


def build(work, check):
    # Reuse the exact sample loop, estimates, and prior calculation of the earlier study.
    work.mkdir(parents=True, exist_ok=True)
    source = (HERE.parent / "src/tasks.rs").read_text()

    def part(start, stop):
        return source[source.index(start) : source.index(stop)]

    task = work / "entry_task.rs"
    task.write_text(
        part("const DISCOUNT", "const OFFERS")
        + part("const STOCK", "pub struct Input")
        + "fn stock(weights:[f64;3]) -> Result<Mdp> {\n"
        + part("    let total = weights.iter()", "struct World")
        + "struct World {mdp:Mdp}\nimpl World {\n"
        + part("    fn sample(", "        if !self.rates")
        + part(
            "        let mut states = Vec::new();\n        for s in 0..self.mdp.states()",
            "impl Pool",
        )
    )
    target = work / "target"
    env = dict(
        os.environ,
        CARGO_TARGET_DIR=str(target),
        CARGO_INCREMENTAL="0",
        CARGO_PKG_RUST_VERSION="1.91",
        ENTRY_TASK=str(task),
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--lib",
            "-j1",
            "-p",
            "arbolearn",
        ],
        cwd=HERE.parents[5],
        env=env,
        check=True,
    )
    binary = work / "entry"
    subprocess.run(
        [
            "clippy-driver" if check else "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            "--extern",
            f"arbolearn={target / 'release/libarbolearn.rlib'}",
            HERE / "worker.rs",
            "-o",
            binary,
        ],
        env=env,
        check=True,
    )
    return binary


class Pick(NamedTuple):
    value: float
    miss: float


def score(truth, action, mask):
    if not 0 <= action < len(truth) or not mask & (1 << action) or mask >> len(truth):
        raise ValueError("invalid candidate mask")
    best = max(x for i, x in enumerate(truth) if mask & (1 << i))
    top = max(truth)
    return Pick(truth[action] - top, top - best)


def rows(binary, task, split):
    seeds = []
    for i in range(64):
        key = f"Arbolearn entry pilot dec29 {split} {task} {i}"
        seeds.append(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8]))
    text = "".join(f"{task} {seed}\n" for seed in seeds)
    data = subprocess.check_output([binary], input=text, text=True)
    groups = {32: [], 64: []}
    lines = data.splitlines()
    if len(lines) != len(seeds) * 16:
        raise ValueError("incomplete screen")
    for i, line in enumerate(lines):
        seed, budget, prior, zero, direct, share, *fields = line.split()
        if (
            int(seed) != seeds[i // 16]
            or int(budget) != (32, 64)[i % 2]
            or len(fields) != 49
        ):
            raise ValueError("unexpected replay order or size")
        truth = list(map(float, fields[-24:]))
        decisions = {}
        for j, name in enumerate(NATIVE + FIXED):
            action, mask = map(int, fields[2 * j : 2 * j + 2])
            decisions[name] = score(truth, action, mask)
        for name, action in (("zero", zero), ("direct", direct), ("share", share)):
            decisions[name] = score(truth, int(action), (1 << 24) - 1)
        groups[int(budget)].append(((float(fields[24]), float(prior)), decisions))
    return groups


def fit(data, feature):
    if not data or len(data) % 4:
        raise ValueError("quartiles require a positive multiple of four")
    x = [pair[feature] for pair, _ in data]
    cuts = sorted(x)[len(data) // 4 :: len(data) // 4]
    bins = [[] for _ in range(4)]
    for paid, (_, results) in zip(x, data, strict=True):
        bins[bisect_right(cuts, paid)].append(results["s3"].value - results["w2"].value)
    return cuts, [math.fsum(g) > 0 for g in bins]


def assign(data, feature, fitted):
    cuts, open_bin = fitted
    return [open_bin[bisect_right(cuts, pair[feature])] for pair, _ in data]


def shift(choices):
    if len(choices) % 8:
        raise ValueError("a decision pool needs eight choices")
    return [choices[i // 8 * 8 + (i + 1) % 8] for i in range(len(choices))]


def train(data):
    def best(family):
        return min(family, key=lambda k: (-math.fsum(r[k].value for _, r in data), k))

    return fit(data, 0), fit(data, 1), best(FIXED), best(NATIVE)


def paired_regret(data, method, reference):
    """Estimate mean excess regret and its standard error across worlds."""
    if len(data) < 16 or len(data) % 8:
        raise ValueError("paired estimates require at least two complete worlds")
    # Pick.value is negative regret. Each seed supplies eight consecutive roots.
    diff = [r[reference].value - r[method].value for _, r in data]
    means = [fmean(diff[i : i + 8]) for i in range(0, len(diff), 8)]
    return fmean(means), stdev(means) / math.sqrt(len(means))


def evaluate(task, budget, data, plan):
    pilot, prior, fixed, native = plan
    paid = assign(data, 0, pilot)
    early = assign(data, 1, prior)
    for (_, r), gate, first, other in zip(data, paid, early, shift(paid), strict=True):
        for key, use in (("gate", gate), ("prior", first), ("shift", other)):
            r[key] = r["s3" if use else "w2"]
        r["best"] = max((r["w2"], r["s3"]), key=lambda p: p.value)
    print(task, budget, sum(paid), "open", sum(early), "prior", fixed, native)
    for key in data[0][1]:
        values = [r[key] for _, r in data]
        loss = -fmean(p.value for p in values)
        miss = fmean(p.miss for p in values)
        changes = [r[key].value - r["w2"].value for _, r in data]
        print(
            key,
            f"{loss:.7f} {miss:.7f} {loss - miss:.7f}",
            sum(p.value >= -1e-10 for p in values),
            sum(p.miss <= 1e-10 for p in values),
            sum(d > 1e-10 for d in changes),
            sum(d < -1e-10 for d in changes),
            f"{min(changes):.7f}",
        )

    regrets = tuple(
        round(-1e6 * fmean(r[key].value for _, r in data))
        for key in ("gate", "w2", fixed, "zero", "best", "direct")
    )
    gate = paired_regret(data, "gate", "w2")
    direct = paired_regret(data, "best", "direct")
    paired = tuple(round(1e6 * v) for v in (*gate, *direct))
    summary = sum(paid), fixed, regrets, paired
    if summary != SCREEN[task, budget]:
        raise ValueError(f"screen mismatch for {task} {budget} {summary}")
    print(f"Direct minus best payoff {direct[0]:.7f}, pool SE {direct[1]:.7f}")


def run(binary):
    plans = {
        (task, budget): train(group)
        for task in TASKS
        for budget, group in rows(binary, task, "dev").items()
    }
    print("method regret missed selection hits covered gains losses worst_against_w2")
    for task in TASKS:
        for budget, group in rows(binary, task, "val").items():
            evaluate(task, budget, group, plans[task, budget])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    run(build(options.work.resolve(), options.check))
