"""Use a single copy of the game loop and one engine to isolate the change in work."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from build import HERE, QUOTA, source

GATE = "pub static TEST_OPENING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);"
BRANCH = "crate::TEST_OPENING.load(std::sync::atomic::Ordering::Relaxed) && "


def change(path, old, new):
    content = path.read_text()
    if content.count(old) != 1:
        raise ValueError(f"unexpected source in {path}")
    path.write_text(content.replace(old, new))


def compile_switch(root, target):
    compiler = ["rustc", "--edition=2024", "-C", "opt-level=3"]
    features = ["default", "learning", "rl", "search"]
    flags = [arg for f in features for arg in ("--cfg", f'feature="{f}"')]
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        scratch = Path(folder)
        source(root, scratch)
        subprocess.run(
            [
                "patch",
                "--batch",
                "--forward",
                "--fuzz=0",
                "-p1",
                "-i",
                HERE / "candidate.patch",
                QUOTA,
            ],
            cwd=scratch,
            check=True,
        )
        change(scratch / QUOTA, "if h.phase == 0\n", "if " + BRANCH + "h.phase == 0\n")
        with (scratch / "src/lib.rs").open("a") as stream:
            stream.write("\n#[doc(hidden)]\n" + GATE + "\n")
        lib = compiler + ["--crate-type", "rlib"]
        subprocess.run(
            [*lib, "--crate-name", "arbolearn", *flags, "src/lib.rs"],
            cwd=scratch,
            check=True,
        )
        # Both calls use the same crate instance. The gate changes once per game.
        reference = ["--extern", "arbolearn=libarbolearn.rlib"]
        game = scratch / "boards.rs"
        game.write_text(
            (HERE / "games.rs")
            .read_text()
            .replace("pub fn run(", "#[inline(never)]\npub fn run(")
            .replace('#[path = "', '#[path = "' + str(HERE) + "/")
        )
        subprocess.run([*lib, *reference, "boards.rs"], cwd=scratch, check=True)
        runner = scratch / "within.rs"
        runner.write_text((HERE / "matches.rs").read_text())
        with runner.open("a") as stream:
            for name, value in (("reference_games", "false"), ("new_games", "true")):
                stream.write(f"""
mod {name} {{
    pub fn run(case: u32, seed: u64, moves: &mut Vec<u8>) -> (u64, u64) {{
        arbolearn::TEST_OPENING.store({value}, std::sync::atomic::Ordering::Relaxed);
        boards::run(case, seed, moves)
    }}
}}
""")
        subprocess.run(
            [
                *compiler,
                *reference,
                "--extern",
                "boards=libboards.rlib",
                "within.rs",
                "-o",
                target,
            ],
            cwd=scratch,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("choose a new executable")
    compile_switch(args.root.resolve(), args.output.absolute())
