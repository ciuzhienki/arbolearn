"""Collect only eligible stages. Use fresh result directories and previously committed keys."""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import capture
import plan
import results
from training import panels, source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
require = source.require


def bind():
    signatures = HERE / "source.sha256"
    for line in signatures.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(
            path.is_relative_to(ROOT)
            and path.resolve() == path
            and capture.sha(path) == expected,
            f"changed source: {name}",
        )
    return capture.sha(signatures)


def library():
    shared = ROOT / "crates/bench/measurements/compute.sha256"
    stamp = hashlib.sha256()
    for line in shared.read_text().splitlines():
        _, name = line.split("  ", 1)
        path = ROOT / name
        require(
            path.is_relative_to(ROOT) and path.resolve() == path,
            "unexpected library path",
        )
        stamp.update(f"{capture.sha(path)}  {name}\n".encode())
    return stamp.hexdigest()


def open_key(keys, stage):
    raw = (keys / f"{stage}.seed").read_text().strip()
    return raw, plan.seeds(stage, raw)


def preserve(source_dir, dest):
    require(source_dir.is_dir() and not dest.exists(), "preflight destination exists")
    for file in sorted(source_dir.rglob("*")):
        require(not file.is_symlink(), "unexpected link")
        if file.is_file():
            copy = dest / file.relative_to(source_dir)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, copy)
            require(capture.sha(file) == capture.sha(copy), "preflight copy failed")


def preflight(out, worker, seed, reuse):
    inputs = out / "input"
    shapes = out / "shape"
    if reuse:
        preserve(reuse / "forward", out / "forward")
        preserve(reuse / "shape", shapes)
        backend = capture.read_json(out / "forward/forward.json")["backend"]
        panels.verify(inputs, shapes / "panels")
        expected = capture.forward.reference(inputs)
        for model in ("cpu", backend):
            for sub in (shapes / model, out / "forward" / model):
                meta = capture.read_json(sub / "run.json")
                board = (
                    shapes / "panels/dev-a.txt"
                    if sub.parent == shapes
                    else inputs / "development.txt"
                )
                require(
                    meta["input"] == capture.sha(board)
                    and meta["code"] == 0
                    and meta["backend"] == model,
                    "preflight setup",
                )
                require(
                    meta["cpu_affinity"] == sorted(os.sched_getaffinity(0))
                    and meta["python"] == platform.python_version(),
                    "preflight environment",
                )
                if model != "cpu":
                    require(meta["board"] == capture.monitor.board(), "preflight board")
                require(
                    meta["binary"] == capture.sha(worker),
                    "preflight used another worker",
                )
                require(
                    meta["model"] == source.FILES["final.f32"],
                    "preflight weights changed",
                )
            err = capture.assess(inputs, out / "forward" / model, expected)
            require(max(err) < capture.forward.LIMIT, "preflight error")
            capture.observe(
                shapes / model, shapes / "panels/dev-a.txt", plan.shapes(seed)
            )
    else:
        backend = capture.check(worker, inputs, out / "forward")
        panels.write(shapes / "panels", panels.development(inputs)[0])
        for model in ("cpu", backend):
            capture.collect(
                worker,
                inputs / "final.f32",
                model,
                shapes / "panels/dev-a.txt",
                plan.shapes(seed),
                shapes / model,
            )
    return backend


def receipt(out, stage):
    files = sorted((out / stage).rglob("*"))
    if stage == "dev-a":
        files += sorted((out / "forward").rglob("*"))
        files += sorted((out / "shape").rglob("*"))
        files = [
            p
            for p in files
            if p.parent != out / "shape/panels" or p.name in ("dev-a.txt", "dev-b.txt")
        ]
    elif stage in panels.STAGES:
        files += sorted((out / "shape/panels").glob(f"{stage}.*"))
    require(not any(p.is_symlink() for p in files), "unexpected link")
    return {p.relative_to(out).as_posix(): capture.sha(p) for p in files if p.is_file()}


def claim(keys, stage, out):
    capture.save(keys / f"{stage}.used", {"freeze": capture.sha(out / "freeze.json")})


def completed(keys, stage, out):
    marker = keys / f"{stage}.used"
    if not marker.exists():
        require(not (out / stage).exists(), "stage exists without a claim")
        return False
    require(
        capture.read_json(marker) == {"freeze": capture.sha(out / "freeze.json")},
        "previous attempt with this key",
    )
    require(
        capture.read_json(out / f"{stage}.json") == receipt(out, stage),
        "incomplete or changed stage, retain the attempt and stop",
    )
    return True


def collect(worker, inputs, keys, out, compare, reuse=None, limit=None, resume=False):
    require(out.exists() == resume, "use a new output or resume an existing attempt")
    require(not (out / "complete.json").exists(), "attempt already complete")
    if limit not in ("dev-a", "dev-b"):
        require(
            compare and compare.is_file() and os.access(compare, os.X_OK),
            "missing position generator",
        )
    require(len(os.sched_getaffinity(0)) == 1, "pin to a single CPU")
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "0") == "0", "select physical GPU 0")
    require(worker.is_file() and os.access(worker, os.X_OK), "missing worker")
    for name, sha in source.FILES.items():
        require(capture.sha(inputs / name) == sha, f"changed {name}")
    out.mkdir(parents=True, exist_ok=resume)
    frozen = {
        "collector": bind(),
        "library": library(),
        "worker": capture.sha(worker),
        "generator": capture.sha(compare) if compare else None,
        "board": capture.monitor.board(),
        "python": platform.python_version(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
        "conditions": plan.SIZE,
        "limit": limit,
        "reuse_calibration": reuse is not None,
    }
    if resume:
        previous = capture.read_json(out / "freeze.json")
        previous.pop("opened_ns")
        require(frozen == previous, "resume settings changed")
        for name, sha in source.FILES.items():
            require(capture.sha(out / "input" / name) == sha, "stored inputs changed")
    else:
        frozen["opened_ns"] = time.time_ns()
        capture.save(out / "freeze.json", frozen)
        for name in source.FILES:
            destination = out / "input" / name
            destination.parent.mkdir(exist_ok=True)
            capture.write(destination, (inputs / name).read_bytes())
    inputs = out / "input"
    work = out / "shape/panels"
    weights = inputs / "final.f32"
    stages = {}
    selected = None
    choice = None
    backend = None
    for stage, count in plan.SIZE.items():
        require(
            capture.sha(worker) == frozen["worker"] and bind() == frozen["collector"],
            "worker or sources changed",
        )
        raw, (board_seed, seed) = open_key(keys, stage)
        directory = out / stage
        if completed(keys, stage, out):
            require(
                resume and (directory / "opened.seed").read_text().strip() == raw,
                "unexpected stage",
            )
            verdict = capture.read_json(directory / "verdict.json")["result"]
            if stage == "dev-a":
                selected = verdict
                backend = capture.read_json(out / "forward/forward.json")["backend"]
            else:
                choice = verdict
            if stage in panels.STAGES:
                stages[stage] = (count, board_seed)
            panels.verify(inputs, work, **stages)
            if stage == limit or verdict is None:
                break
            continue
        claim(keys, stage, out)
        directory.mkdir()
        capture.write(directory / "opened.seed", (raw + "\n").encode("ascii"))
        if stage == "dev-a":
            backend = preflight(out, worker, seed, reuse)
        if stage in panels.STAGES:
            require(
                choice and compare and compare.is_file(), "missing gate or generator"
            )
            require(capture.sha(compare) == frozen["generator"], "changed solver")
            start = time.monotonic_ns()
            panels.generate(inputs, work, stage, count, board_seed, compare)
            capture.save(
                directory / "generate.json",
                {
                    "binary": capture.sha(compare),
                    "elapsed_ns": time.monotonic_ns() - start,
                },
            )
            stages[stage] = (count, board_seed)
        panels.verify(inputs, work, **stages)
        path = work / f"{stage}.txt"
        truth = plan.legal_labels(count)
        _, answers = capture.collect(
            worker, None, "fixture", path, truth, directory / "labels"
        )
        labels = answers[truth[0].key]["labels"]
        if stage in panels.STAGES:
            require(
                (work / f"{stage}.tsv").read_bytes() == table_labels(labels),
                "label disagreement",
            )
        requests = plan.schedule(stage, seed, selected)
        _, replies = capture.collect(
            worker, weights, backend, path, requests, directory / "study", labels
        )
        table = results.group(stage, selected, labels, requests, replies)
        if stage == "dev-a":
            selected = results.tune(table)
            verdict = selected
        else:
            choice, contrasts, screen = results.assess(
                stage, seed, table, selected, choice
            )
            capture.save(directory / "gates.json", gates(contrasts, screen))
            verdict = choice
        capture.save(directory / "verdict.json", {"result": verdict})
        capture.save(out / f"{stage}.json", receipt(out, stage))
        print(stage, verdict, flush=True)
        if stage == limit or verdict is None:
            break
    require(
        capture.sha(worker) == frozen["worker"]
        and bind() == frozen["collector"]
        and library() == frozen["library"],
        "worker or sources changed during collection",
    )
    capture.save(out / "complete.json", {"last": stage, "limit": limit})


def gates(contrasts, screen):
    return {
        "screen": screen,
        "pairs": [{k: str(v) for k, v in d.items()} for d in contrasts],
    }


def table_labels(labels):
    body = "".join(
        f"{i}\t{a}\t{v}\n" for i, row in labels.items() for a, v in row.items()
    )
    return panels.HEADER + body.encode("ascii")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("worker", "input", "keys", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--compare", type=Path)
    cli.add_argument("--reuse-calibration", type=Path)
    cli.add_argument("--limit", choices=tuple(plan.SIZE))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    collect(
        args.worker.resolve(),
        args.input,
        args.keys,
        args.output,
        args.compare,
        args.reuse_calibration,
        args.limit,
        args.resume,
    )
