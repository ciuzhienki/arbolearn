"""Run read-only predictions and paired comparisons on both sealed panels."""
# usage: python3 -BS assess.py ROOT WORKER OUTPUT [--verify]

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from effects import GAMES, POSITIONS, analysis, require, risk, verdict
from seal import batches, verify

# isort: split
from jobs import invoke, outcomes, save, sha


def unique(root):
    seen = set()
    keep = {}
    for stage, count in (("legacy", 7), ("fit", 16), ("a", 8), ("b", 8)):
        where = root / stage
        require(
            (where / "control.json").read_bytes()
            == (root / "legacy/control.json").read_bytes(),
            stage,
        )
        lines = (where / "moves.sha256").read_text().splitlines()
        require(len(lines) == count * 48, (stage, "history count"))
        accepted = set()
        for index, line in enumerate(lines):
            digest, num = line.split("  ")
            require(
                re.fullmatch("[0-9a-f]{64}", digest) and str(index) == num,
                "history key",
            )
            if digest not in seen:
                accepted.add((index // 48, index % 16, (index // 16) % 3))
            seen.add(digest)
        keep[stage] = accepted
    return keep


def panel(root, folder, stage, worker, rows, locks, keep, replay):
    tests = batches(root / "games", stage, 8)
    log = folder / stage
    if not replay:
        invoke(worker, "score", root / "fit/models", tests, log, rows)
    vectors = defaultdict(lambda: defaultdict(dict))
    for job, pos, score in outcomes(log, rows, tests):
        _, name, beta, _, s = job
        values = vectors[beta][name]
        key = (s, *pos)
        require(key not in values, "duplicate result")
        values[key] = score
    seeds = list(dict.fromkeys(t[-1] for t in rows))
    cases = []
    output = {}
    for beta, raw in vectors.items():
        report, games = analysis(raw, locks[str(beta)], seeds, keep[stage])
        output[str(beta)] = report
        for name, grouped in games.items():
            for key in GAMES:
                cases.append([beta, name, *key, *grouped[key]])
    output["records"] = {
        p.name: sha(p) for p in [*tests, tests[0].parent / "moves.sha256"]
    }
    output["outcomes"] = sha(log)
    output["omitted_in_sensitivity"] = [
        list(p) for p in POSITIONS if p not in keep[stage]
    ]
    casefile = folder / (stage + "-games.json")
    if replay:
        require(json.loads(casefile.read_text()) == cases, "game summaries changed")
    else:
        save(casefile, cases)
    return output


def run(base, worker, folder, replay):
    rows, locks = verify(base, worker)
    keep = unique(base / "games")
    if not replay:
        folder.mkdir(parents=True)
    results = {
        p: panel(base, folder, p, worker, rows, locks, keep, replay) for p in ("a", "b")
    }
    results["family"] = risk()
    results["both"] = {
        t: verdict(results["a"][t]["contrasts"], results["b"][t]["contrasts"])
        for t in ("1", "2")
    }
    results["unique"] = {stage: len(v) for stage, v in keep.items()}
    results["seal"] = sha(base / "sealed.json")
    target = folder / "summary.json"
    if replay:
        require(json.loads(target.read_text()) == results, "analysis changed")
    else:
        save(target, results)
    print("analysis", sha(target))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("worker", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--verify", action="store_true")
    opt = cli.parse_args()
    run(opt.base, opt.worker, opt.folder, opt.verify)
