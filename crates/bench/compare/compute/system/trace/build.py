# usage: python3 -BS build.py DIRECTORY [--arm]
"""Add a private trace to the registered window build while retaining its controls."""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from window import build as window

USAGE = "python3 -BS build.py DIRECTORY [--arm]"


def inventory():
    paths = [HERE / name for name in ("build.py", "trace.rs", "protocol.md")]
    paths += [
        window.HERE / name for name in ("source.sha256", "mismatch.tsv", "cuts.tsv")
    ]
    lines = window.inventory().decode().splitlines(keepends=True)
    for path in paths:
        lines.append(
            f"{window.sha(path.read_bytes())}  {path.relative_to(window.ROOT)}\n"
        )
    return "".join(sorted(lines, key=lambda s: s[66:])).encode()


def registered():
    ids = inventory()
    if ids != (HERE / "source.sha256").read_bytes():
        raise ValueError("trace sources changed")
    return ids


def observer(text):
    start = "pub(super) fn train<'a>("
    body = text[text.index(start) : text.index("#[test]")]
    sync = "                    run.sync();\n                }"
    project = "            let mut projection = index.as_ref().map(|i| i.attach(&run));"
    # Copy the loop and expose the choice of cuts, optional padding, and post-step values.
    for old, new in (
        (start, "pub(super) fn observed<'a>("),
        (
            "    trace: &mut Vec<u8>,",
            "    trace: &mut Vec<u8>,\n    monitor: &mut super::trace::Monitor<'_>,",
        ),
        (
            'let cuts = if arm == "resume" { &CUTS[..] } else { &[] };',
            "let cuts = monitor.cuts;",
        ),
        (project, "            let index = monitor.prepare(first, index);\n" + project),
        (
            "cache::step(&mut run, &mut projection)?",
            "cache::observed(&mut run, &mut projection, |i, p, h| monitor.refreshed(i, p, h))?",
        ),
        (
            sync,
            sync + "\n                monitor.step(&run, index.as_ref(), loss.huber)?;",
        ),
    ):
        if body.count(old) != 1:
            raise ValueError("unrecognized window loop")
        body = body.replace(old, new)
    return body


def cache_observer(text):
    # The target evaluation runs only when its cached values need refreshing.
    start = "pub(super) fn step("
    body = text[text.index(start) :]
    for old, new in (
        (start, "pub(super) fn observed("),
        (
            "    cache: &mut Option<Cache<'_>>,",
            "    cache: &mut Option<Cache<'_>>,\n    mut record: impl FnMut(&Index, usize, &[f32]),",
        ),
        (
            "        cache.previous.clear();",
            "        record(table, state.position, &cache.hidden);\n        cache.previous.clear();",
        ),
    ):
        if body.count(old) != 1:
            raise ValueError("unrecognized projection cache")
        body = body.replace(old, new)
    return body


def inject(target):
    fingerprint = window.inject(target)
    module = target / "bench/q_control/plan/cpu/compute/window"
    rewrite = window.stage.rewrite
    rewrite(module / "mod.rs", "mod tests;", "mod tests;\nmod trace;")
    path = module / "index.rs"
    rewrite(path, "    restored: usize,", "    pub(super) restored: usize,")
    body = observer(path.read_text())
    rewrite(path, "#[test]", body + "#[test]")
    cache = module.parent / "cache.rs"
    with cache.open("a") as out:
        out.write("\n" + cache_observer(cache.read_text()))
    shutil.copyfile(HERE / "trace.rs", module / "trace.rs")
    return fingerprint


def main():
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arm", action="store_true")
    args = cli.parse_args()
    target = args.directory
    base = window.registered()
    source = registered()
    fingerprint = inject(target)
    if fingerprint != (window.HERE / "base.sha256").read_text().split()[0]:
        raise ValueError("wrong base")
    (target / "study.sha256").write_bytes(source)
    if args.arm:
        window.build(target, "aarch64", base, fingerprint)
        settings = json.loads((target / "build.json").read_bytes())
        keys = [
            "arch",
            "binary",
            "cargo",
            "compiler_trace",
            "cross",
            "flags",
            "rustc",
            "source",
            "zig",
        ]
        config = {name: settings[name] for name in keys}
        config["study"] = window.sha(source)
        if source != registered():
            raise ValueError("trace changed during build")
        (target / "trace.json").write_text(json.dumps(config, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
