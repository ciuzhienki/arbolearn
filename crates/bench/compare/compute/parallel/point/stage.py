"""Stage two scalar readers in one binary. The only kernel difference is reader.patch."""
# usage: python3 -BS stage.py OUTPUT [--same]

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "propagation"))
sys.path.insert(1, str(HERE.parent / "feedback/batch/guide"))
from build import DEVICE, ROOT, inputs, require, sha, signature
from posterior_revision import GUIDE, restore

sys.path.insert(0, str(ROOT))
from scripts.measurement.relocation import restore_games

BASE = "cee90014fd665a5706461abfeff0c5bf3cf8520e694ee0b8e18ea66356fd81b7"
CHANGED = "1a34ff78aaca707e3d4a4102cf5859605117201f4b722bc2d73561b73ad001ec"
PATCH = "d5e38078257b410015a96d50be891d2fdfb4394cd10695db32bcc29626f32d09"
LEAN = "e5e44358cbd31d43229acb3e866fa143b323e0c6d0ac934cb7e4ab858f51cf96"
VISITS = "6295da2de803a9e907c8c64b579db0e64ce1a66a48dc5f007f1bab1199d34c73"

SELECT = """
static FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn direct_reader(enabled: bool) {
    FAST.store(enabled, std::sync::atomic::Ordering::Relaxed);
}
fn selected() -> bool {
    FAST.load(std::sync::atomic::Ordering::Relaxed)
}
"""


def apply(directory, reverse, *, visits=False):
    path = HERE / ("visits.patch" if visits else "reader.patch")
    require(
        sha(path.read_bytes()) == (VISITS if visits else PATCH), "changed candidate"
    )
    flags = ["--reverse"] if reverse else []
    subprocess.run(
        ["git", "apply", *flags, path],
        cwd=directory,
        env={
            "PATH": os.environ["PATH"],
            "GIT_CEILING_DIRECTORIES": str(directory.parent),
        },
        check=True,
    )


def replace(path, anchor, value):
    text = path.read_text()
    require(text.count(anchor) == 1, f"expected one {anchor} in {path.name}")
    path.write_text(text.replace(anchor, value))


def instrument(src):
    # Keep both compiled paths independent. Select before the one shared launch.
    with (src / "lib.rs").open("a") as stream:
        stream.write(SELECT)
    with (src / "kernel.rs").open("a") as stream:
        stream.write(
            "\n#[allow(dead_code, unused_imports)]\npub(crate) mod reference;\n"
        )
    # The CPU row dispatcher takes this parameter record by value.
    # Share its type so both arms have exactly the same signature.
    shape = src / "kernel/revalue.rs"
    original = shape.read_text()
    marker = original.index("pub(crate) struct Settings {")
    start = original.rindex(
        '#[cfg_attr(feature = "cuda", derive(CubeType))]', 0, marker
    )
    end = original.index("\n}", marker) + 2
    record = original[start:end]
    replace(shape, record, record.replace("\n    ", "\n    pub(crate) "))
    replace(
        src / "kernel/reference/revalue.rs",
        record,
        "use crate::kernel::revalue::Settings;",
    )
    search = src / "cuda/targets/search.rs"
    text = search.read_text()
    start = text.index("#[cube(launch)]\nfn labels<")
    end = text.index("\n}", start) + 2
    labels = text[start:end].replace("fn labels<", "pub(super) fn labels<")
    with search.open("a") as stream:
        stream.write(
            "\nmod reference {\nuse super::*;\nuse crate::kernel::reference::revalue;\n"
            + labels
            + "\n}\n"
        )
    for file, call, control in (
        ("forest.rs", "revalue::row", "crate::kernel::reference::revalue::row"),
        (
            "forest/estimates.rs",
            "revalue::targets",
            "crate::kernel::reference::revalue::targets",
        ),
        (
            "forest/estimates.rs",
            "revalue::prior_targets",
            "crate::kernel::reference::revalue::prior_targets",
        ),
        (
            "cuda/targets/search/project.rs",
            "labels::launch::<F>",
            "super::reference::labels::launch::<F>",
        ),
        *(
            (
                f"cuda/targets/search/{f}.rs",
                "revalue::update::launch",
                "crate::kernel::reference::revalue::update::launch",
            )
            for f in ("snapshot", "ranked")
        ),
    ):
        replace(
            src / file,
            call + "(",
            f"(if crate::selected() {{ {call} }} else {{ {control} }})(",
        )


def driver(src):
    main = src / "bin"
    main.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "worker.rs", main / "reader.rs")
    private = main / "reader"
    private.mkdir()
    for file in ("tasks.rs", "words.rs"):
        shutil.copyfile(HERE.parent / "spread/driver" / file, private / file)
    tasks = private / "tasks.rs"
    # One legal move, ties throughout, and two distinct payoff coordinates.
    replace(
        tasks,
        "if sparse && i + 3",
        'if pattern == "chain" && i > 0 { return None; }\n                    if sparse && i + 3',
    )
    replace(tasks, '"mixed" | "one"', '"mixed" | "one" | "chain" | "ties" | "general"')
    replace(
        tasks,
        "            budget,",
        '            budget,\n            search_single_action: pattern == "chain",',
    )
    replace(
        tasks,
        "            let actions = (0..width)",
        '            let value = if pattern == "ties" { 0. } else { value };\n            let actions = (0..width)',
    )
    replace(
        tasks,
        "                    Some(Edge {\n                        prior,",
        """                    let reward = if pattern == "ties" { 0. } else { reward };
                    let other = if matches!(pattern, "general" | "ties") {
                        (rng.next_u64() % 17) as f64 / 32. - 0.25
                    } else { -reward };
                    Some(Edge {
                        prior,""",
    )
    replace(tasks, "reward: vec![reward, -reward],", "reward: vec![reward, other],")
    replace(
        tasks,
        "                player: s % 2,",
        '                player: if pattern == "ties" { 0 } else { s % 2 },',
    )


def control(out):
    names = inputs()
    # restore_games supplies both parts of the former benchmark package.
    names.remove(Path("crates/bench/Cargo.toml"))
    out.mkdir(parents=True)
    for name in sorted(names):
        source = ROOT / name
        require(source.is_file() and not source.is_symlink(), f"missing {name}")
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / name)
    names.difference_update(restore(out))
    names.discard(GUIDE)
    restore_games(ROOT, out, names)
    original = signature(out, names)
    require(original in (BASE, CHANGED, LEAN), "use the registered device sources")
    if original == LEAN:
        apply(out, True, visits=True)
        require(signature(out, names) == CHANGED, "intermediate fingerprint")
    if original != BASE:
        apply(out, True)
    require(signature(out, names) == BASE, "control fingerprint")
    return names


def candidate(out, names):
    apply(out, False)
    require(signature(out, names) == CHANGED, "candidate fingerprint")


def stage(out, same):
    names = control(out)
    src = out / DEVICE
    kernel = src / "kernel"
    reference = kernel / "reference"
    shutil.copytree(kernel / "revalue", reference / "revalue")
    shutil.copyfile(kernel / "revalue.rs", reference / "revalue.rs")
    (reference / "expectation.rs").write_text(
        (kernel / "expectation.rs")
        .read_text()
        .replace("revalue::layout::", "reference::revalue::layout::")
    )
    (kernel / "reference.rs").write_text(
        "use super::*;\nmod expectation;\npub(crate) mod revalue;\n"
    )
    if not same:
        candidate(out, names)
    instrument(src)
    driver(src)
    paths = [p.relative_to(out) for p in out.rglob("*") if p.is_file()]
    print(signature(out, paths), "AA" if same else "AB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--same", action="store_true")
    args = parser.parse_args()
    stage(args.output.resolve(), args.same)
