"""Locate the onset of parameter and loss drift outside timed student fits.

Run each trainer once in its own process. Retain only the comparison, and
decode one pair of group snapshots at a time. Both complete JSONL streams
are spooled to temporary files. Allow space for two models per group. For step-level
resolution use group 1. That changes the compiled boundary, so also test
the original group size before comparing with an independently timed fit.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_student as check


def compare(rust, jax, group, *, probe=None):
    """Audit paired JSONL streams, preserving sequence and global indices."""
    history = []
    work = None
    histories = {"rust": [], "jax": []}
    endpoints = {}
    for index, pair in enumerate(zip_longest(rust, jax), start=1):
        if None in pair:
            raise ValueError("unpaired student checkpoint")
        rows = [json.loads(raw, object_pairs_hook=check._unique) for raw in pair]
        left, right = rows
        a = check.checkpoint(left, "Student", index)
        b = check.checkpoint(right, "JAX", index)
        if index == 1:
            work = a
        if a != work or b != work or group != a["group_steps"]:
            raise ValueError("inconsistent checkpoint workload")
        step = left["step"]
        for name, row in zip(histories, rows, strict=True):
            histories[name].extend(row["losses"])
            if step == work["steps"]:
                endpoints[name] = {
                    "losses": check.f32_digest(histories[name]),
                    "final": check.f32_digest(row["weights"]),
                }
        del row
        losses = check.loss_error(left["losses"], right["losses"], step - group)
        weights = check.weights_error(work, left["weights"], right["weights"])
        entry = {"step": step, "weights": weights, "losses": losses}
        if probe is not None and step < work["steps"]:
            entry["next_batch"] = probe(work, step, left["weights"], right["weights"])
        history.append(entry)
        # Large model arrays must not live into the next pair's decode.
        del left, right, rows
    if work is None or len(history) != work["groups"]:
        raise ValueError("incomplete student checkpoints")
    return {"workload": work, "checkpoints": history, "f32_sha256": endpoints}


def timed_report(path):
    """Read either compare_student's original directory or a bundled report."""

    def read(source):
        return json.loads(source.read_bytes(), object_pairs_hook=check._unique)

    if not path.is_dir():
        return read(path)
    run = read(path / "run.json")
    files = [path / f"pair-{i}.json" for i in range(len(run["order"]))]
    if set(path.glob("pair-*.json")) != set(files):
        raise ValueError("incomplete or extra timed pair files")
    return {"run": run, "pairs": [read(f) for f in files]}


def verify_fit(metrics, report):
    """Match the exported f32 endpoints to every independent timed process."""
    pairs = report["pairs"]
    run = report["run"]
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("empty timed comparison")
    if run["order"] != [pair["order"] for pair in pairs]:
        raise ValueError("inconsistent timed worker order or count")
    if any(run[key] != metrics[key] for key in ("program_sha256", "record_sha256")):
        raise ValueError("timed and traced programs or inputs disagree")
    for item in (run, *pairs):
        if "deterministic_ops_requested" in item and (
            item["deterministic_ops_requested"]
            is not metrics["deterministic_ops_requested"]
        ):
            raise ValueError("XLA deterministic mode differs")
        if item.get("program_sha256", run["program_sha256"]) != run["program_sha256"]:
            raise ValueError("timed student program changed")
    for pair in pairs:
        for name, trainer in (("rust", "Student"), ("jax", "JAX")):
            arm = pair["arms"][name]
            if (
                check._workload(arm, trainer) != metrics["workload"]
                or arm["record_sha256"] != metrics["record_sha256"]
            ):
                raise ValueError("timed student workload differs")
            if arm["f32_sha256"] != metrics["f32_sha256"][name]:
                raise ValueError(
                    f"timed {name} losses or final weights differ from trace"
                )
            check.verify_digests(arm)
    return len(pairs)


def run(binary, record, group, *, relu=False):
    """Snapshot a single input and compare two fresh GPU workers."""
    binary = binary.resolve(strict=True)
    program = check.binary_id(binary)
    payload = record.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    env = os.environ.copy()
    paths = [str(HERE.parent), str(HERE.parents[1] / "training")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        JAX_PLATFORMS="cuda",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    deterministic = check.deterministic_ops_requested(env)
    with TemporaryDirectory() as tmp, TemporaryFile() as rust, TemporaryFile() as jax:
        path = Path(tmp) / "input.json"
        path.write_bytes(payload)
        del payload
        options = [path, str(group), "--trace"]
        for command, output in (
            ([binary, "--student-training", *options], rust),
            ([sys.executable, "-B", "-m", "othello_fit.worker", *options], jax),
        ):
            subprocess.run(command, env=env, timeout=1800, check=True, stdout=output)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("student trace input changed")
            if check.binary_id(binary) != program:
                raise ValueError("student program changed")
            output.seek(0)
        probe = None
        if relu:
            sys.path[:0] = paths[:2]
            from othello_fit.gates import prepare

            # Workers are already gone. This optional third process only
            # evaluates saved weights and never contributes to fit times.
            with redirect_stdout(sys.stderr):
                probe = prepare(path)
        metrics = compare(rust, jax, group, probe=probe)
    return {
        "program_sha256": program,
        "record_sha256": digest,
        "deterministic_ops_requested": deterministic,
        **metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument(
        "--relu", action="store_true", help="audit ReLU derivatives on each next batch"
    )
    parser.add_argument(
        "--paired", type=Path, help="require agreement with all timed fit fingerprints"
    )
    args = parser.parse_args(argv)
    if args.group < 1:
        parser.error("--group must be positive")
    result = run(args.program, args.record, args.group, relu=args.relu)
    if args.paired:
        report = timed_report(args.paired)
        result["matched_pairs"] = verify_fit(result, report)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
