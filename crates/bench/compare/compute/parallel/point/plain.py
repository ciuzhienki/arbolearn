"""Build single-reader workers without a dispatch branch in either library."""

import argparse
from pathlib import Path

from stage import DEVICE, candidate, control, driver, replace, signature


def prepare(tree, changed):
    names = control(tree)
    if changed:
        candidate(tree, names)
    src = tree / DEVICE
    driver(src)
    path = src / "bin/reader.rs"
    replace(path, "use arbolearn_device::direct_reader;", "fn direct_reader(_: bool) {}")
    replace(
        path,
        "        let _ = batch.stones;",
        "        let _ = batch.stones;\n        let construction = Instant::now();",
    )
    replace(
        path,
        '        #[cfg(feature = "cuda")]\n        let original',
        """        let search = construction.elapsed().as_nanos();
        let first = Instant::now();
        let output = forest.targets(Rule::GREEDY, Rule::Visits).unwrap();
        let duration = first.elapsed().as_nanos();
        eprintln!("FIRST {label} {search} {duration} {:016x}", checksum(&output.words()));
        #[cfg(feature = "cuda")]
        let original""",
    )
    return names


def stage(tree, changed):
    prepare(tree, changed)
    files = [p.relative_to(tree) for p in tree.rglob("*") if p.is_file()]
    return signature(tree, files)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    for arm, changed in (("base", False), ("direct", True)):
        root = args.directory.resolve() / arm
        print(stage(root, changed), arm)
