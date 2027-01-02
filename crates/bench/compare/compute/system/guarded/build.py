# usage: python3 -BS build.py DIRECTORY [--arch aarch64|x86_64]
"""Apply one guard to a disposable copy of the registered inventory study."""

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from window import build as prior

USAGE = "python3 -BS build.py DIRECTORY [--arch aarch64|x86_64]"
FILES = (
    "protocol.md",
    "seeds.sha256",
    "safety.rs",
    "build.py",
    "runner.py",
    "model.py",
    "review.py",
    "test_review.py",
)
PROGRAMS = prior.PROGRAMS | {"runner": HERE / "runner.py", "model": HERE / "model.py"}


def inventory():
    paths = [HERE / name for name in FILES] + [
        prior.HERE / "source.sha256",
        prior.HERE / "row.rs",
        prior.PARENT / "churn/protocol.md",
    ]
    lines = [
        f"{prior.sha(p.read_bytes())}  {p.relative_to(prior.ROOT)}\n" for p in paths
    ]
    return "".join(
        sorted(
            [*prior.inventory().decode().splitlines(True), *lines], key=lambda s: s[66:]
        )
    ).encode()


def registered():
    prior.registered()
    ids = inventory()
    if ids != (HERE / "source.sha256").read_bytes():
        raise ValueError("guarded sources changed")
    return ids


def inject(target):
    original = prior.inject(target)
    module = target / "bench/q_control/plan/cpu/compute/window"
    rewrite = prior.stage.rewrite
    rewrite(module / "mod.rs", "mod tests;", "mod tests;\nmod safety;")
    shutil.copyfile(HERE / "safety.rs", module / "safety.rs")
    rewrite(
        module / "mod.rs",
        "    Ok(replay)",
        """    for batch in &replay.batches {
        let n = batch.base.len();
        let roots = &batch.successors.as_ref().ok_or("missing successors")?.roots;
        if !SIZES.contains(&n)
            || batch.actions.current.len() != n * replay.inputs
            || roots.next.len() != n * replay.inputs
            || roots.slots.is_empty()
        {
            return Err("batch outside the guard contract".into());
        }
    }
    Ok(replay)""",
    )
    path = module / "index.rs"
    rewrite(
        path,
        "    tables: usize,",
        "    tables: usize,\n    discarded_tables: usize,\n    fallback_updates: usize,\n    discarded_bytes: usize,",
    )
    probe = "            let mut projection = index.as_ref().map(|i| i.attach(&run));"
    rewrite(
        path,
        probe,
        """            let index = match index {
                Some(i) if i.count == 1 => {
                    let bytes = i.inputs.capacity() * size_of::<f32>()
                        + (i.rows.capacity() + i.starts.capacity()) * size_of::<usize>();
                    work.discarded_bytes = work.discarded_bytes.max(bytes);
                    work.discarded_tables += 1;
                    work.fallback_updates += end - first;
                    None
                }
                other => other,
            };
"""
        + probe,
    )
    return original


def build(target, arch, ids, source):
    prior.build(target, arch, prior.registered(), source)
    cfg = json.loads((target / "build.json").read_bytes())
    for field, new in (("runner", "engine.py"), ("model", "model_base.py")):
        path = target / PROGRAMS[field].name
        path.rename(target / new)
        shutil.copyfile(PROGRAMS[field], path)
        cfg[field] = prior.sha(path.read_bytes())
    for name in ("seeds.sha256", "seeds.txt"):
        shutil.copyfile(HERE / name, target / name)
    cfg["seeds"] = (target / "seeds.sha256").read_text().split()[0]
    cfg["study"] = prior.sha(ids)
    if ids != registered():
        raise ValueError("input drift")
    (target / "build.json").write_text(json.dumps(cfg, sort_keys=True) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--arch", choices=("aarch64", "x86_64"))
    args = cli.parse_args()
    inputs = registered()
    fingerprint = inject(args.directory)
    if fingerprint != (prior.HERE / "base.sha256").read_text().split()[0]:
        raise ValueError("staged source mismatch")
    (args.directory / "study.sha256").write_bytes(inputs)
    print(f"{prior.sha(inputs)}  study.sha256")
    if args.arch:
        build(args.directory, args.arch, inputs, fingerprint)
