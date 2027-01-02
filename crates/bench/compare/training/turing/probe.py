"""Instrument one retrospective activation in a private copy and test its influence."""

import argparse
import gzip
import json
import os
import subprocess
from pathlib import Path

from accuracy import call, recorded, require
from accuracy_review import choices, metrics
from panel import sha
from reference import replay
from stage import export

MARK = "    for row in product.chunks_exact_mut(offsets.len()) {"
BEFORE = """
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let selected = RELU && offsets.len() == 47 && product.len() == 13*47
        && SEQ.fetch_add(1, Ordering::Relaxed) % 129 == 79;
    let cell = 11 * 47 + 43;
    if selected {
        let x = product[cell] + offsets[43];
        eprintln!("before {:08x}", x.to_bits());
    }
"""
AFTER = """
    if selected {
        if std::env::var_os("ARB_PROBE_POSITIVE").is_some() {
            product[cell] = f32::MIN_POSITIVE;
        }
        eprintln!("after {:08x}", product[cell].to_bits());
    }
"""


def build(work):
    source = work / "source"
    export(source, "confirmation", wider=True)
    gate = source / "crates/burn/src/_network/activation.rs"
    code = gate.read_text()
    require(code.count(MARK) == 1, "ambiguous gate")
    end = code.index("\n}", code.index(MARK))
    gate.write_text(code[:end].replace(MARK, BEFORE + MARK) + AFTER + code[end:])
    print("activation", sha(gate), flush=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", work / "target")).resolve()
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--locked",
            "--manifest-path",
            source / "crates/burn/Cargo.toml",
            "--example",
            "q_control",
            "--target-dir",
            target,
            "--no-default-features",
            "--features",
            "cpu-fast,mlp-plan,search",
        ],
        check=True,
    )
    return target / "release/examples/q_control"


def fit(program, spec, out, forced):
    env = dict(os.environ, RAYON_NUM_THREADS="1")
    env.pop("ARB_PROBE_POSITIVE", None)
    mode = "forced" if forced else "original"
    if forced:
        env["ARB_PROBE_POSITIVE"] = "1"
    log = out / f"{mode}.log"
    with (
        log.open("xb") as f,
        subprocess.Popen(
            [program, json.dumps(spec, sort_keys=True), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=f,
            env=env,
            text=True,
        ) as worker,
    ):
        header = call(worker)
        first = call(worker, {"train": 1})
        run = call(worker, {"train": 5})
        model = call(worker, "verify")
        quality = call(worker, {"score": run["values"]})
    require(worker.returncode == 0, "worker failed")
    result = {
        "header": header,
        "fit": run,
        "model": model,
        "quality": quality,
        "warmup": first,
        "total_ns": 0,
    }
    with gzip.open(out / f"{mode}.json.gz", "xt") as stream:
        json.dump(result, stream, allow_nan=False)
    return result


def gate(log, mode, forced):
    trace = log.read_text().splitlines()
    print(mode, trace[:2], len(trace))
    require(len(trace) == 14 and trace == trace[:2] * 7, "expected one event per fit")
    require(trace[0] == "before 00000000", "unexpected activation input")
    require(
        trace[1] == ("after 00800000" if forced else "after 00000000"), "gate result"
    )


def compare(root, work, *, archived=False):
    recorded(root / "b", "b")
    with gzip.open(root / "b/17-10.json.gz", "rt") as f:
        original = json.load(f)["wider-burn"]
    problem = original["header"]["problem"]
    spec = problem["spec"]
    require(
        spec["method"] == "returns"
        and spec["batch"] == 13
        and spec["steps"] == 129
        and spec["hidden"] == 47,
        "changed fit",
    )
    require(problem["samples"][79 * 13 + 11]["state"] == 31, "changed sample")
    exact = replay(original["header"], configured=True)
    if not archived:
        work.mkdir()
        program = build(work)
        print("worker", sha(program))
    for forced in (False, True):
        mode = "forced" if forced else "original"
        if archived:
            with gzip.open(work / f"{mode}.json.gz", "rt") as f:
                result = json.load(f)
        else:
            result = fit(program, spec, work, forced)
        gate(work / f"{mode}.log", mode, forced)
        for k in ("problem", "weights", "build"):
            require(result["header"][k] == original["header"][k], k)
        if not forced:
            for field in ("losses", "values"):
                require(
                    result["fit"][field] == original["fit"][field], "control mismatch"
                )
            for field in ("model", "quality"):
                require(result[field] == original[field], "control mismatch")
        require(
            result["fit"]["losses"][:80] == original["fit"]["losses"][:80],
            "early difference",
        )
        summary = metrics(result, exact)
        moves = choices(result["fit"]["values"])
        print("errors", {k: v for k, v in summary.items() if k.endswith("_max")})
        print(
            "unchanged moves",
            moves == choices(original["fit"]["values"]),
            result["quality"],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    compare(args.archive, args.work)
