# usage: python3 -BS prepare.py DIRECTORY
"""Stage a pair of successor rules in a private copy of the existing example."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
sys.path.insert(1, str(DIR.parent))

from support import prepare as base

insert = base.insert


def problem(source):
    source = insert(
        source,
        "pub struct Problem {",
        """pub struct Problem {
    #[serde(skip)]
    prefix: Option<bool>,
    #[serde(skip)]
    trace: std::cell::RefCell<(Vec<u8>, u64)>,""",
    )
    source = insert(
        source,
        "            optimal,",
        """            optimal,
            prefix: None,
            trace: Default::default(),""",
    )
    source = insert(
        source,
        "pub(crate) fn logged(spec: Spec)",
        "pub(crate) fn logged(spec: Spec, prefix: bool, late: bool)",
    )
    source = insert(
        source,
        "data.spec = spec;",
        "data.spec = spec;\n        data.prefix = Some(prefix);",
    )
    source = insert(source, "pub fn rows(", "fn complete_rows(")
    start = source.index("pub(crate) fn logged")
    logged = insert(
        source[start:], "for _ in 0..spec.steps {", "for t in 0..spec.steps {"
    )
    logged = insert(
        logged,
        "let action = if behavior.index(128) == Some(0) {",
        """let ticket = behavior.index(128).ok_or("empty ticket set")?;
                let action = if Self::explore(late, t, ticket) {""",
    )
    return source[:start] + logged + "\n" + (DIR / "menus.rs").read_text()


def private_files():
    files = base.private_files()
    files["q_control/problem.rs"] = problem(files["q_control/problem.rs"])
    code = insert(
        files["stream/mod.rs"],
        "struct Source {",
        "struct Source {\n    sampling_ns: u64,",
    )
    code = insert(
        code,
        "            initial,\n",
        "            initial,\n            sampling_ns,\n",
    )
    code = insert(
        code,
        "let data = Problem::logged(Spec {",
        """Self::variant(task, steps, replay, initial, false, false)
    }

    fn variant(task: Task, steps: usize, replay: u64, initial: u64, prefix: bool, late: bool) -> Result<Self> {
        let start = std::time::Instant::now();
        let data = Problem::logged(Spec {""",
    )
    files["stream/mod.rs"] = insert(
        code,
        "        })?;\n        let inputs",
        "        }, prefix, late)?;\n        let sampling_ns = start.elapsed().as_nanos() as u64;\n        let inputs",
    )
    name = "stream/biased/mod.rs"
    worker = files[name]
    head = worker[: worker.index("#[derive(serde::Deserialize)]")]
    head = insert(
        head,
        "mod support;",
        '#[allow(dead_code, reason = "only the empirical planner is a control")]\nmod support;',
    )
    files[name] = head + (DIR / "worker.rs").read_text()
    return files


def prepare(folder, discover):
    if not discover:
        base.verify(DIR / "rust.sha256", base.ROOT)
    base.stage(folder)
    extras = private_files()
    for name, content in extras.items():
        target = folder / "bench" / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(content)
    response = subprocess.check_output(
        [
            "cargo",
            "test",
            "--manifest-path",
            folder / "Cargo.toml",
            "--release",
            "--offline",
            "--locked",
            "--features",
            "cpu-fast,mlp-plan",
            "--example",
            "q_stream",
            "--no-run",
            "--message-format=json-render-diagnostics",
        ]
    )
    builds = list(map(json.loads, response.splitlines()))
    [program] = [
        Path(row["executable"])
        for row in builds
        if row.get("executable") and row["target"]["name"] == "q_stream"
    ]
    shutil.copy2(program, folder / "worker")
    base.require(
        extras == private_files()
        and all((folder / "bench" / n).read_text() == src for n, src in extras.items()),
        "modified staged inputs",
    )
    # The inherited dep-info aliases include the older worker header and sampler.
    inherited = base.inventory(builds, folder)
    names = {row.split("  ", 1)[1] for row in inherited.splitlines()}
    names.update(
        str((DIR / f).relative_to(base.ROOT))
        for f in ("prepare.py", "menus.rs", "worker.rs")
    )
    sources = base.manifest(base.ROOT, sorted(names))
    base.require(
        discover or sources == (DIR / "rust.sha256").read_text(),
        "compiler inputs changed",
    )
    (folder / "inputs.sha256").write_text(sources)
    (folder / "build.sha256").write_text(
        base.manifest(folder, ["inputs.sha256", "worker"])
    )
    print("Build inputs", len(names), hashlib.sha256(sources.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true", help="before freezing only")
    args = parser.parse_args()
    prepare(args.directory.resolve(), args.discover)
