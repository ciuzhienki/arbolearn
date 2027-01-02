"""Install the continuing labelled-group tests in a disposable Rust tree."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from published.stage import put, stage


def install(folder, name, source, public=False, sequence=False):
    data = source if isinstance(source, bytes) else (HERE / source).read_bytes()
    put(folder / f"{name}.rs", data)
    visibility = "pub(crate) " if public else ""
    with folder.with_suffix(".rs").open("a") as file:
        file.write('\n#[cfg(all(test, feature = "profile-rolling"))]\n')
        if sequence:
            file.write(f'#[path = "sequence/{name}.rs"]\n')
        file.write(f"{visibility}mod {name};\n")


def prepare(work):
    probes = stage(work, False, "separate")
    subprocess.run(
        [
            "patch",
            "--batch",
            "--forward",
            "--fuzz=0",
            "-p1",
            "-i",
            HERE / "deferred.patch",
        ],
        cwd=work,
        check=True,
    )
    base = work / "burn"
    groups = base / "bench/graph/groups"
    # A lone immutable group binds its examples when recording. Replaying
    # this group still has to import the schedule for the current Adam time.
    path = groups.with_suffix(".rs")
    text = path.read_text()
    original = "let inputs = self.inputs.as_ref().ok_or(Error::Dimensions)?;"
    if text.count(original) != 1:
        raise ValueError("unexpected group staging source")
    path.write_text(
        text.replace(
            original,
            """let Some(inputs) = &self.inputs else {
            let mut refresh = Inputs::default();
            refresh.push(schedule, source)?;
            return Ok(refresh);
        };""",
        )
    )
    # sequence.rs itself uses an explicit #[path] within groups.rs.
    install(groups / "sequence", "resume", "resume.rs", public=True, sequence=True)
    window = probes.get("labelled/window.rs", "window.rs")
    install(groups / "sequence", "window", window, sequence=True)
    install(base / "src/supervised/tests", "labelled", "supervised.rs")
    install(base / "src/planning", "labelled", "policy.rs")
    timings = base / "src/supervised/tests/labelled"
    install(timings, "timing", "timing/probe.rs")
    put(
        timings / "timing/fixture.rs",
        (base / "bench/supervised/fixture.rs").read_bytes(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory.resolve())
