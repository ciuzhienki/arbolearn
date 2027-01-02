"""Check the public training inputs, rate choices, and final model digests.

This check uses recorded evaluations. Confirming the scores requires a separate training replay.
"""
# usage: python3 -BS selection.py BASE

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from effects import require

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from jobs import METHODS, grid, inputs, outcomes, sha

SEEDS = {"dev": 4, "select": 8, "fit": 8}
PAIRED = {"Match", "Cross4", "Cross3", "Mean4", "Mean3"}
SHARED = {"Direct4", "Hajek4", "Log4"}
CAPPED = SHARED | {"Jack4", "Top4", "Plain4", "Prior", "Power"}
REFERENCES = {"Dense", "Dense4", "DenseRidge", "Stratified"}
CHARGED = set(METHODS) - PAIRED - REFERENCES - {"Mean", "Ordered", "Context4"}


def verify_inputs(base, published):
    seal = base / "sealed.json"
    require(f"{sha(seal)}  sealed.json" in published.splitlines(), "unexpected seal")
    records = json.loads(seal.read_bytes())["inputs"]
    require(len(records) == 43, "sealed input count")
    for name, digest in records.items():
        require(sha(base / name) == digest, f"changed input {name}")
    return len(records)


def seeds(stage, published):
    name = "time" if stage == "fit" else stage
    (opened,) = re.findall(rf'"{name}"\s*:\s*"([0-9a-f]{{64}})"', published)
    raw = bytes.fromhex(opened)
    commitment = hashlib.sha256(raw).hexdigest()
    plan = (HERE.parent / "precision-plan.md").read_text()
    require(f"| {name} | `{commitment}` |" in plan.splitlines(), f"{name} seed")
    return [
        int.from_bytes(
            hashlib.sha256(raw + f"student/{j}".encode()).digest()[:8], "big"
        )
        for j in range(SEEDS[stage])
    ]


def schedule(base, stage, rates, published):
    stream = seeds(stage, published)
    rows = []
    for beta in (1, 2):
        for name in METHODS:
            for rate in rates[str(beta)][name]:
                for seed in stream:
                    rows.append((len(rows), name, beta, rate, seed))
    require(inputs(rows) == (base / stage / "jobs").read_bytes(), f"{stage} schedule")
    return rows


def rank(records, size):
    """Each setting has a contiguous block of matched seeds and positions."""

    def setting(record):
        (_, name, beta, rate, _), _, _ = record
        return beta, name, rate

    table = defaultdict(list)
    for (beta, name, rate), block in groupby(records, setting):
        losses = [scores[0] for _, _, scores in block]
        require(len(losses) == size, f"{name} evaluation count")
        table[f"{beta} {name}"].append([math.fsum(losses) / size, rate])
    return {key: sorted(pairs) for key, pairs in table.items()}


def finalists(table, keep):
    return {
        str(beta): {
            name: [r for _, r in table[f"{beta} {name}"][:keep]] for name in METHODS
        }
        for beta in (1, 2)
    }


def locks(table, beta):
    def best(pool):
        return min((*table[f"{beta} {name}"][0], name) for name in pool)[2]

    return [best(pool) for pool in (PAIRED, CAPPED, CHARGED, SHARED)]


def verify_weights(fit, count):
    lines = (fit / "weights.sha256").read_text().splitlines()
    require(len(lines) == count, "fit weight count")
    for j, line in enumerate(lines):
        name = f"models/{j}.bin"
        require(line == f"{sha(fit / name)}  {name}", f"changed fit/{name}")


def run(base):
    if (base / "records/feedback-learn").is_dir():
        base = base / "records/feedback-learn"
    published = (HERE / "reproduce.md").read_text()
    count = verify_inputs(base, published)
    legacy = base / "games/legacy"
    rates = {
        str(b): {name: grid(name, "dev", b, legacy) for name in METHODS} for b in (1, 2)
    }
    for stage, panels, keep in (("dev", [4], 2), ("select", [5, 6], 1)):
        folder = base / stage
        rows = schedule(base, stage, rates, published)
        tests = [legacy / f"panel-{j:02}.bin" for j in panels]
        records = outcomes(folder / "evaluation", rows, tests)
        positions = len(tests) * 48
        table = rank(records, SEEDS[stage] * positions)
        rates = finalists(table, keep)
        for name, computed in (("means", table), ("next", rates)):
            saved = json.loads((folder / f"{name}.json").read_bytes())
            require(computed == saved, f"{stage} {name}")
        print(stage, "jobs", len(rows), "evaluations", len(rows) * positions)
    chosen = {str(b): locks(table, b) for b in (1, 2)}
    require(chosen == json.loads((base / "select/locks.json").read_bytes()), "locks")
    rows = schedule(base, "fit", rates, published)
    require(len(rows) == 448, "fit size")
    verify_weights(base / "fit", len(rows))
    print("locks", json.dumps(chosen))
    print("sealed inputs", count, "fit jobs and model digests", len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "base", type=Path, help="extraction root or records/feedback-learn"
    )
    try:
        run(cli.parse_args().base)
    except (OSError, ValueError) as error:
        cli.error(str(error))
