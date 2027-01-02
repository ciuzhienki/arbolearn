# usage: python3 -BS review.py --records DIR [--sources]
"""Reconstruct the policy, label, timing, and paired CPU tables from every record."""

import argparse
import hashlib
import re
from pathlib import Path

from decode import TASKS, decode, require
from metrics import labels, policies, timing, upper
from run import ARCHES, HERE, PANELS, ROOT, groups

USAGE = "python3 -BS review.py --records DIR [--sources]"
SOURCE = {"probe.rs", "run.py", "protocol.md", "seeds.txt"}
READERS = {"decode.py", "metrics.py", "review.py", "test_review.py"}
HEADERS = {
    "panels": "arch panel runs elapsed_ns process_ns fraction",
    "labels": (
        "arch task panel runs live_rows b0 b1 b2 b3 b4 pad_seeds pad_changes "
        "max_pad pair_single exposed_pairs pair_seeds changed_exposed "
        "changed_other max_split"
    ),
    "policies": (
        "arch task panel runs reads eligible near min_gap any_seeds upper "
        "arm changed_rows vulnerable changed_actions max_abs"
    ),
    "cross": (
        "task panel runs final_mismatch losses_differ reads eligible "
        "near_arm min_gap_arm seeds rows_differ vulnerable_arm action_changes max_abs"
    ),
    "costs": (
        "arch task panel fit_ns copy_ns last_copy_ns label_ns read_ns "
        "clock_ns other_ns total_ns"
    ),
    "timing": (
        "arch task arm verdict ordinary_ns arm_ns aa_a aa_b min_repeat max_repeat "
        "a b ratio low high vs_first vs_repeat pos0 pos1 pos2 pos3"
    ),
    "changes": "arch task panel seed step row from_action to_action arm gap max_error",
}


def check(folder, inventory, required):
    seen = set()
    path = HERE / inventory
    require(path.is_file() and not path.is_symlink(), f"missing {inventory}")
    for line in path.read_text().splitlines():
        digest, rel = line.split("  ", 1)
        require(
            rel not in seen
            and not Path(rel).is_absolute()
            and ".." not in Path(rel).parts
            and re.fullmatch("[0-9a-f]{64}", digest),
            "invalid digest inventory",
        )
        target = folder / rel
        require(target.is_file() and not target.is_symlink(), f"missing {rel}")
        require(
            hashlib.sha256(target.read_bytes()).hexdigest() == digest, f"changed {rel}"
        )
        seen.add(rel)
    require(required <= seen, f"incomplete {inventory}")
    return seen


def inputs(folder, sources):
    names = {f"{arch}-{key}.txt" for arch in ARCHES for key in PANELS}
    require(folder.is_dir() and not folder.is_symlink(), "missing margins records")
    require({p.name for p in folder.iterdir()} == names, "incomplete or extra records")
    require(check(folder, "records.sha256", names) == names, "bad inventory")
    if sources:
        required = {str((HERE / key).relative_to(ROOT)) for key in SOURCE}
        required.update(
            {
                "crates/burn/bench/q_control/problem.rs",
                "crates/burn/examples/average.rs",
                "crates/burn/Cargo.lock",
                "crates/burn/src/dqn/_batch.rs",
                "crates/burn/src/_inference/policy.rs",
                "crates/envs/src/lib.rs",
            }
        )
        check(ROOT, "source.sha256", required)
        files = {str((HERE / key).relative_to(ROOT)) for key in READERS}
        check(ROOT, "analysis.sha256", files)


def render(row):
    return "\t".join(f"{x:.10g}" if isinstance(x, float) else str(x) for x in row)


def results(folder):
    rows = {key: [head.split()] for key, head in HEADERS.items()}
    record = {}
    for arch in ARCHES:
        eligible = arch == "aarch64"
        cases = {}
        binaries = set()
        for phase in PANELS:
            current, wall, cpu, binary = decode(folder, arch, phase)
            binaries.add(binary)
            cases.update(current)
            if phase in "AB" and 10 * cpu < 9 * wall:
                eligible = False
            rows["panels"].append([arch, phase, len(current), wall, cpu, cpu / wall])
        require(len(binaries) == 1, "changed worker")
        record[arch] = cases
        for task in TASKS:
            for phase in (*PANELS, "AB"):
                subset = [cases[seed, task] for key in phase for seed in groups()[key]]
                prefix = [arch, task, phase]
                n = len(subset)
                rows["labels"].append([*prefix, n, *labels(subset)])
                summary, arms, failures = policies(subset)
                bound = upper(summary[-1]) if phase == "AB" else "-"
                for key, values in arms.items():
                    rows["policies"].append([*prefix, n, *summary, bound, key, *values])
                if phase != "AB":
                    rows["changes"].extend([arch, task, *f] for f in failures)
                    costs = [
                        sum(x) for x in zip(*(s.costs for s in subset), strict=True)
                    ]
                    rows["costs"].append([*prefix, *costs])
                else:
                    for i, arm in enumerate(("pair", "sum"), 2):
                        measure = timing(subset, i, eligible)
                        rows["timing"].append([arch, task, arm, *measure])
    left, right = [record[a] for a in ARCHES]
    for key, case in left.items():
        case.matched(right[key])
    for task in TASKS:
        for phase in (*PANELS, "AB"):
            sample = [left[seed, task] for key in phase for seed in groups()[key]]
            final = losses = 0
            for case in sample:
                peer = right[case.seed, case.task]
                final += case.final != peer.final
                losses += sum(
                    a[-1] != b[-1]
                    for a, b in zip(case.batches, peer.batches, strict=True)
                )
            summary, arms, failures = policies(sample, right)
            rows["cross"].append(
                [task, phase, len(sample), final, losses, *summary, *arms["cpu"]]
            )
            if phase != "AB":
                rows["changes"].extend(["cross", task, *f] for f in failures)
    tables = {}
    for name, data in rows.items():
        require(all(len(row) == len(data[0]) for row in data), f"ragged {name}")
        tables[f"{name}.tsv"] = "".join(render(row) + "\n" for row in data)
    return tables


def review(folder, sources=False):
    inputs(folder, sources)
    tables = results(folder)
    for name, text in tables.items():
        path = HERE / name
        require(
            path.is_file()
            and not path.is_symlink()
            and path.read_bytes() == text.encode(),
            f"changed {name}",
        )
    return tables["panels.tsv"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    args = cli.parse_args()
    print(review(args.records, args.sources), end="")
