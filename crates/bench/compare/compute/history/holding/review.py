"""Verify the source manifest and reproduce every exact comparison without an archive."""

import argparse
import hashlib
from fractions import Fraction as F

from operator_q import require
from proof import examples
from screen import HERE, TASKS, task_screen

HEADERS = {
    "chain": "stay method first_correct value value_error",
    "delay": "method first_correct continued switched policy_loss",
    "bias": "draws mean_repeat mean_once wrong_bank mean_d_fixed wrong_d_bank",
    "tasks": "task live pairs tickets loops paid_loops trapped both_ways reset uniform optimum orders exact_solves improvements factor min_r max_r",
    "work": "task method dense sparse setup dense_divisions sparse_divisions crossing fused_dense fused_sparse dense_total sparse_total",
    "results": "task method sweep policy_pairs order_stops scaled_regret worst_regret gain_vs_d worst_change wins ties losses",
    "gate": "task best_order gain_vs_order gain_vs_d removed_best quality dense sparse worst_late tail train",
}
FILES = (
    "protocol.md",
    "operator_q.py",
    "proof.py",
    "screen.py",
    "review.py",
    "test_holding.py",
)


def sources():
    root = HERE.parents[5]
    paths = [HERE / name for name in FILES]
    paths.extend(HERE.parent / "eligibility" / name for name in ("design.py", "law.py"))
    paths.extend(
        root / name
        for name in (
            "crates/envs/src/grid.rs",
            "crates/burn/bench/q_control/problem.rs",
        )
    )
    require(all(p.is_file() and not p.is_symlink() for p in paths), "source files")
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n"
        for p in paths
    )


def locked():
    manifest = HERE / "source.sha256"
    require(manifest.read_text() == sources(), "source mismatch")
    lines = (HERE / "lock.tsv").read_text().splitlines()
    require(len(lines) == 2 and lines[0] == "utc\tfile\tsha256", "lock schema")
    stamp, filename, digest = lines[1].split("\t")
    require(
        stamp.endswith("Z")
        and filename == manifest.name
        and hashlib.sha256(manifest.read_bytes()).hexdigest() == digest,
        "source lock",
    )


def render(name, rows):
    columns = HEADERS[name].split()
    require(rows and all(len(r) == len(columns) for r in rows), "table shape")

    def field(x):
        return f"{float(x):.12g}" if isinstance(x, F) else str(x)

    return "".join("\t".join(map(field, r)) + "\n" for r in [columns, *rows])


def verify(write):
    locked()
    if write:
        require(
            all(not (HERE / f"{k}.tsv").exists() for k in HEADERS),
            "tables already exist",
        )
    outputs = {k: [] for k in HEADERS}
    outputs.update(examples())
    for task in range(len(TASKS)):
        task_screen(task, outputs)
    for key, result in outputs.items():
        table = HERE / f"{key}.tsv"
        data = render(key, result)
        if write:
            with table.open("x") as handle:
                handle.write(data)
        require(data == table.read_text(), f"changed {key}")
    return render("gate", outputs["gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="create all tables in an empty results directory",
    )
    print(verify(parser.parse_args().write), end="")
