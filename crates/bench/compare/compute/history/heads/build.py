# usage: python3 -BS build.py DIRECTORY [--build | --arm]
"""Stage extra private tests beside the CPU cursor. Use one binary for all arms."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = HERE.parents[1] / "system"
sys.path.insert(1, str(SYSTEM))
import stage


def variants(folder):
    """Leave Cache unchanged. Generate Fresh and Owned from the same step body."""
    path = folder / "cache.rs"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "c1a0876ba01fceb1eabe0696424630d0bf3dacb684357558feb2ee12f73c55f9"
    ):
        raise ValueError("unexpected reference cache")
    source = path.read_text()
    step = source[source.index("pub(super) fn step(") :]
    begin = step.index("    // Comparing bits")
    evaluate = step.index("    evaluate(\n        shape,\n        weights,", begin)
    finish = step.index("    run.work.targets.clone_from", evaluate)
    # Same unconditional refresh as in system/repetition/build.py.
    recompute = """
    evaluate(
        shape,
        &state.target,
        &table.inputs,
        &mut cache.hidden,
        &mut cache.target,
    );
    cache.refreshes += 1;
"""
    fresh = step[:begin].replace("fn step(", "fn fresh(") + recompute + step[evaluate:]
    # An owned copy changes only where the unchanged readout gets its target scores.
    prefix = step[:begin].replace(
        "fn step(", "fn owned(\n    transfer: super::owner::Transfer,"
    )
    owned = (
        prefix
        + "    if transfer == super::owner::Transfer::Cold {"
        + recompute
        + "    }\n"
        + step[evaluate:finish]
        + """    if transfer == super::owner::Transfer::Same {
        cache.target.copy_from_slice(&cache.online);
    }
"""
        + step[finish:]
    )
    # This arm does not need a second target weight copy.
    start = source.index("    pub(super) fn attach(")
    end = source.index("    pub(super) fn size(", start)
    attach = source[start:end].replace("fn attach(", "fn attach_owned(")
    attach = attach.replace("Vec::with_capacity(run.state.target.len())", "Vec::new()")
    if "Vec::new()" not in attach or "previous: Vec::with_capacity" in attach:
        raise ValueError("unrecognized shadow allocation")
    path.write_text(
        source + "\n" + fresh + "\n" + owned + "\nimpl Index {\n" + attach + "}\n"
    )
    with path.open("a") as out:
        out.write("""
impl Cache<'_> {
    pub(super) fn target_bits(&self) -> Vec<u32> {
        self.target.iter().map(|x| x.to_bits()).collect()
    }
}
""")
    shutil.copyfile(HERE / "owner.rs", folder / "owner.rs")
    with (folder / "mod.rs").open("a") as out:
        out.write("\nmod owner;\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    target = args.directory.resolve()
    source = stage.prepare(target)
    folder = target / "bench/q_control/plan/cpu/compute"
    variants(folder)
    shutil.copyfile(HERE / "build.py", target / "heads-builder.py")
    lock = [
        target / "heads-builder.py",
        target / "inputs.sha256",
        *(folder / x for x in ("owner.rs", "mod.rs", "cache.rs")),
    ]
    rows = [
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(target)}\n"
        for f in lock
    ]
    digest = "".join(rows).encode()
    (target / "heads.sha256").write_bytes(digest)
    print(hashlib.sha256(digest).hexdigest(), " heads.sha256")
    if args.build or args.arm:
        stage.build(target, args.arm, source)
        if any(
            hashlib.sha256(f.read_bytes()).hexdigest() != row[:64]
            for f, row in zip(lock, rows, strict=True)
        ):
            raise ValueError("staged sources changed during the build")


if __name__ == "__main__":
    main()
