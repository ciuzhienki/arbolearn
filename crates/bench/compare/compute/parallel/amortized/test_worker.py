"""Challenge an independently built Rust worker using public synthetic inputs."""

import argparse
import io
import subprocess
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run as collector
from check import require
from panels import RULES, decode, digest, gate, order, request, select, verify
from prices import Plan
from tables import render
from test_panels import case


def synthetic(n, width, cap):
    stages = []
    for i in range(n):
        row = [(0, (0, 0))]
        for j in range(width):
            value = 1 + (i * 13 + j * 11) % 59
            cost = (1 + (i * 3 + j * 7) % 17, 1 + (i * 7 + j * 2) % 13)
            row.append((value, cost))
        stages.append(tuple(row))
    return Plan(cap, tuple(stages))


def staged(binary):
    """Use short, public menus to check that a corrupt receipt closes the next split."""
    data = {
        "fit": [synthetic(2, 1, (3, 4))],
        "develop": [synthetic(3 + i % 2, 1, (1 + i // 2, 4)) for i in range(32)],
        "transfer": [synthetic(3 + i % 2, 2, (1 + i // 2, 4)) for i in range(32)],
    }
    opened = []
    for cpus, priority in (([0, 1], 15), ([0], 0)):
        with (
            patch("os.sched_getaffinity", return_value=cpus, create=True),
            patch("os.nice", return_value=priority),
        ):
            try:
                collector.resources()
            except ValueError:
                continue
            raise ValueError("invalid execution budget accepted")

    def ready(_, split):
        opened.append(split)
        return b"public"

    with tempfile.TemporaryDirectory() as empty, redirect_stdout(io.StringIO()):
        path = Path(empty)
        (path / "source.sha256").write_text("fixture")
        meta = collector.encode(
            {
                "flags": collector.FLAGS,
                "source": digest(b"fixture"),
                "worker": digest(binary.read_bytes()),
            }
        )
        (path / "environment.json").write_bytes(meta)
        with patch.multiple(
            collector,
            HERE=path,
            source=lambda: "fixture",
            reveal=ready,
            resources=lambda: None,
            inputs=lambda _, split: data[split],
        ):
            _, locks, report = collector.cycle(path, binary, path, "develop")
            require(opened == ["fit", "develop"], "premature transfer")
            (path / "fit.json").rename(path / "original")
            with patch("subprocess.run", side_effect=AssertionError("measured again")):
                _, repeat, checked = collector.cycle(
                    path, binary, path, "develop", resume=True
                )
            require(
                locks == repeat and dict(render(report)) == dict(render(checked)),
                "resume",
            )
            opened.clear()
            (path / "fit.json").write_text('{"ns": []}')
            try:
                collector.cycle(path, None, path, "all")
            except ValueError:
                require(opened == ["fit"], "corrupt receipt")
            else:
                raise ValueError("invalid receipt accepted")
            for changed, count in (
                ("FP", 58),
                ("FPG", 58),
                ("FPG", 70),
                ("FPG", 50),
                ("FG", 50),
                ("PG", 50),
            ):
                sub = path / f"force-{changed}-{count}"
                sub.mkdir()
                (sub / "environment.json").write_bytes(meta)
                with patch.multiple(collector, **fixture(changed, count)):
                    _, phases, report = collector.cycle(sub, binary, sub, "all")
                require(
                    ("revisit" in phases) == ("G" in changed), "unchanged prediction"
                )
                require(
                    not any(
                        r["stage"] == "revisit"
                        and r["control"].endswith("0")
                        and r["metric"] == "wall"
                        for r in report["contrasts"]
                    ),
                    "unpaired clocks",
                )
                require(
                    ("transfer" in phases) == (count == 50), "old control protection"
                )


def fixture(changed, count):
    """Force a candidate and pop-count counterexample without changing any worker inputs or checks."""
    first = [case(58, 60, 90, 100)] * 32

    def tune(plans, roots, half):
        pick, summary = select(plans, roots, half)
        if half is not None:
            for name in RULES:
                if name in changed:
                    pick[name] = (initial[name] + 1) % 729
                else:
                    pick[name] = initial[name]
        else:
            initial.update(pick)
        return pick, summary

    def decision(rows, phase, previous, retained):
        if phase == "develop":
            saved.append(rows)
            return gate(first, phase)
        if phase == "revisit":
            require(previous is saved[0], "previous observations")
            return gate([case(count, 80, 90, 100)] * 32, phase, first)
        require(
            set(retained) == {x + "0" for x in changed if x != "G"},
            "protected controls",
        )
        return gate(rows, phase, previous, retained)

    initial = {}
    saved = []
    return {"select": tune, "gate": decision}


def run(binary):
    plans = [synthetic(6, 1, (11, 23)), synthetic(8, 2, (19, 27))]
    results = {}

    def exercise(name, data, models):
        jobs = [order(b"synthetic fixture", i, name, models) for i in range(len(data))]
        trial = subprocess.run(
            [binary], input=request(data, jobs), stdout=subprocess.PIPE, check=True
        )
        observed, _ = decode(trial.stdout, jobs)
        verify(data, observed, name, models)
        results[name] = observed
        for changed in (trial.stdout[:-30], trial.stdout + b"1\n"):
            try:
                decode(changed, jobs)
            except ValueError:
                continue
            raise ValueError("malformed stream accepted")

    for name in ("fit", "half"):
        exercise(name, plans, {})
    roots = results["fit"]
    initial, _ = select(plans, roots)
    revised, _ = select(plans, roots, results["half"])
    require(set(initial) == set(RULES) == set(revised), "selection")
    extra = [
        synthetic(7, 2, (0, 0)),
        synthetic(12, 1, (42, 52)),
        synthetic(9, 2, (51, 68)),
    ]
    exercise("develop", plans + extra, initial)
    exercise("revisit", plans + extra, revised)
    for k in (0, 728):
        exercise("transfer", extra, {**dict.fromkeys(RULES, k), "P0": 91, "F0": 364})
    staged(binary)
    print(
        "Checked synthetic price grids, interruptions, tie rules, and full decisions."
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--worker", required=True, type=Path)
    run(args.parse_args().worker.resolve())
