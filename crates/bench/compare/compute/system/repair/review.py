# usage: python3 -BS review.py --records DIR [--sources]
"""Recover paired training effects and costs from the complete checkpoint records."""

import argparse
import hashlib
import re
from pathlib import Path

import compare
from read import TASKS, decode, require
from run import ARCHES, HERE, PANELS, ROOT, groups

USAGE = "python3 -BS review.py --records DIR [--sources]"
SOURCE = {
    "probe.rs",
    "state.rs",
    "run.py",
    "protocol.md",
    "seeds.txt",
    "../margins/probe.rs",
    "../margins/run.py",
    "../margins/seeds.txt",
}
READERS = {
    "read.py",
    "compare.py",
    "review.py",
    "test_review.py",
    "../margins/decode.py",
    "../margins/metrics.py",
}
HEADERS = {
    "panels": "arch panel runs wall_ns cpu_ns fraction digest_ns",
    "summary": (
        "task panel seeds exposed_seeds exposures native guard improved harmed both "
        "p_corrected guard_upper result"
    ),
    "components": (
        "task panel comparison seeds divergent loss_steps max_loss "
        "cut_online cut_target cut_first cut_second end_online end_target "
        "end_first end_second actions"
    ),
    "first": (
        "task panel seeds labels_differ first_single terminal_matches_x86 "
        "duplicate_matches_x86 losses_differ earlier_loss max_label"
    ),
    "examples": (
        "task panel seed first_label first_loss arm terminal duplicate x86 "
        "arm_loss_at_label x86_loss_at_label"
    ),
    "costs": (
        "arch task panel runs live single resumed_single terminal_changes duplicate_changes "
        "max_duplicate native_ns repeat_ns detached_ns guard_ns reset_ns resumed_ns "
        "checkpoint_bytes witness_ns other_ns elapsed_ns"
    ),
    "timing": (
        "arch task arm verdict ordinary_ns arm_ns aa_a aa_b min_repeat max_repeat "
        "a b ratio low high vs_first vs_repeat pos0 pos1 pos2 pos3 min_ratio "
        "max_ratio guard_over_detached"
    ),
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
            "invalid inventory",
        )
        target = folder / rel
        require(target.is_file() and not target.is_symlink(), f"missing {rel}")
        require(
            hashlib.sha256(target.read_bytes()).hexdigest() == digest, f"changed {rel}"
        )
        seen.add(rel)
    require(required <= seen, f"incomplete {inventory}")
    return seen


def files(names):
    return {str((HERE / name).resolve().relative_to(ROOT)) for name in names}


def inputs(folder, sources):
    names = {f"{arch}-{panel}.txt" for arch in ARCHES for panel in PANELS}
    require(folder.is_dir() and not folder.is_symlink(), "missing repair records")
    require({p.name for p in folder.iterdir()} == names, "incomplete or extra records")
    require(check(folder, "records.sha256", names) == names, "invalid record inventory")
    if sources:
        required = files(SOURCE)
        required.update(
            {
                "crates/burn/Cargo.lock",
                "crates/burn/bench/q_control/problem.rs",
                "crates/burn/src/_checkpoint.rs",
                "crates/burn/src/dqn/_batch.rs",
                "crates/burn/src/dqn/_returns.rs",
            }
        )
        check(ROOT, "source.sha256", required)
        check(ROOT, "analysis.sha256", files(READERS))


def render(row):
    return "\t".join(f"{x:.10g}" if isinstance(x, float) else str(x) for x in row)


def results(folder):
    rows = {key: [header.split()] for key, header in HEADERS.items()}
    data = {}
    for arch in ARCHES:
        eligible = arch == "aarch64"
        cases = {}
        binaries = set()
        for panel in PANELS:
            current, wall, cpu, digest, hashes = decode(folder, arch, panel)
            rows["panels"].append(
                [arch, panel, len(current), wall, cpu, cpu / wall, hashes]
            )
            if panel in "AB" and 10 * cpu < 9 * wall:
                eligible = False
            binaries.add(digest)
            cases.update(current)
        require(len(binaries) == 1, "worker changed")
        data[arch] = cases
        for task in TASKS:
            for panel in (*PANELS, "AB"):
                selected = [cases[s, task] for key in panel for s in groups()[key]]
                rows["costs"].append([arch, task, panel, *compare.cost(selected)])
                if panel == "AB":
                    for i, name in enumerate(["detached", "guard"], 2):
                        rows["timing"].append(
                            [
                                arch,
                                task,
                                name,
                                *compare.paired_time(selected, i, eligible),
                            ]
                        )
    arm, native = data["aarch64"], data["x86_64"]
    for task in TASKS:
        for panel in (*PANELS, "AB"):
            pairs = [
                (arm[seed, task], native[seed, task])
                for key in panel
                for seed in groups()[key]
            ]
            rows["summary"].append([task, panel, *compare.primary(pairs, panel)])
            for i, name in [(0, "native"), (3, "guard")]:
                rows["components"].append(
                    [task, panel, name, *compare.outcomes(pairs, i)]
                )
            for cpu, column in (("arm-local", 0), ("x86-local", 1)):
                same = [(x[column], x[column]) for x in pairs]
                rows["components"].append(
                    [task, panel, cpu, *compare.outcomes(same, 0, 3)]
                )
            numbers, examples = compare.first(pairs)
            rows["first"].append([task, panel, *numbers])
            if panel in ("A", "B") and examples:
                rows["examples"].append([task, *examples[0]])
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
    return tables["summary.tsv"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    args = cli.parse_args()
    print(review(args.records, args.sources), end="")
