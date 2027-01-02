"""Rebuild the paired decision and optionally rerun f32 searches on saved scores."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import audit
import schedule as s
import tables
from schedule import d

# isort: split
import runtime
from review import natural, unique
from sessions.check import telemetry


def replay(binary, encoded, job, raw, scores):
    with tempfile.TemporaryDirectory() as temp:
        common = Path(temp)
        run = common / "job"
        run.mkdir()
        d.write(common / "roots.txt", encoded)
        d.save(run / "job.json", job)
        d.write(run / "replay.f32", scores)
        subprocess.run(
            [binary, "--replay", run],
            check=True,
            timeout=120,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        copy = json.loads((run / "results.json").read_bytes(), object_pairs_hook=unique)
        d.check(
            copy["replay"] is True and (run / "scores.f32").read_bytes() == scores,
            "replay stream",
        )
        for left, right in zip(raw["runs"], copy["runs"], strict=True):
            a, b = left["result"], right["result"]
            d.check(all(a[k] == b[k] for k in audit.WIDTHS), "changed replay columns")
            for x, y in zip(a["calls"], b["calls"], strict=True):
                d.check(
                    all(
                        x[k] == y[k]
                        for k in ("events", "mode", "offset", "rows", "bytes")
                    ),
                    "changed replay trace",
                )


def binding(folder, binary_sha, encoded):
    paths = [
        folder / f"{i:02}.{ext}"
        for i in range(len(s.jobs()))
        for ext in ("json", "f32")
    ]
    return {
        "binary": binary_sha,
        "roots": d.digest(encoded),
        "calls": len(s.jobs()),
        "files": d.digest(d.listing(paths, folder)),
    }


def reproduce(folder, binary, encoded):
    start = time.monotonic_ns()
    checks = binding(folder, d.sha(binary), encoded)
    for i, job in enumerate(s.jobs()):
        raw = json.loads(
            (folder / f"{i:02}.json").read_bytes(), object_pairs_hook=unique
        )
        d.check(
            all(raw[k] == v for k, v in job.items())
            and raw["fixture"] is False
            and raw["replay"] is False,
            "CPU verification source",
        )
        replay(binary, encoded, job, raw, (folder / f"{i:02}.f32").read_bytes())
    d.check(checks == binding(folder, d.sha(binary), encoded), "changed replay inputs")
    return {**checks, "start": start, "stop": time.monotonic_ns()}


def check_anchors(data, anchors):
    model = d.forward.parameters(data)
    rows = []
    for (n, mode, index), (board, scores) in sorted(anchors.items()):
        expected = d.forward.predict(model, *board[:2])
        gap = max(abs(x - y) for x, y in zip(scores, expected, strict=True))
        d.check(gap < d.forward.LIMIT, "independent predictor disagreement")
        rows.append({"rows": n, "mode": mode, "slot": index, "max_error": gap})
    return rows


def rebuild(folder, inputs, recorded, fresh, binary):
    identity = s.identity()
    jobs = s.jobs()
    expected = {"seed.hex", "build.json", "claim.json", "status.json"} | {
        f"{i:02}.{ext}" for i in range(len(jobs)) for ext in ("json", "f32")
    }
    d.check({p.name for p in folder.iterdir()} == expected, "record set")
    inventory = d.inventory(folder)
    if recorded:
        d.check(inventory == (s.HERE / "records.sha256").read_bytes(), "archive digest")
    seed = s.reveal((folder / "seed.hex").read_text().removesuffix("\n"))
    roots = s.panel(seed)
    model = s.weights(inputs)
    claim = d.load(folder / "claim.json")
    build = d.load(folder / "build.json")
    s.verify(build, claim, fresh)
    d.check(all(claim[k] == v for k, v in identity.items()), "changed claim")
    status = d.load(folder / "status.json")
    # The shared check also rejects a failed final idle check, failure flags,
    # unfinished attempts and nonpositive preparation times.
    samples = telemetry(status, claim)
    receipt = status["reproduction"]
    certified = binding(folder, build["binary"], s.boards.encode(roots))
    d.check(
        all(receipt[k] == v for k, v in certified.items())
        and natural(receipt["start"])
        and natural(receipt["stop"])
        and status["stop"] <= receipt["start"] < receipt["stop"],
        "CPU reproduction receipt",
    )
    last = claim["start"] + status["stage_ns"] + status["features_ns"]
    records, plans, anchors = [], {}, {}
    for i, (job, stats) in enumerate(zip(jobs, status["runs"], strict=True)):
        d.check(
            all(natural(stats[k]) for k in ("start", "stop", "cpu_ns", "rss_kib"))
            and last <= stats["start"] < stats["stop"] <= status["stop"]
            and stats["exit"] == 0,
            "worker intervals",
        )
        last = stats["stop"]
        runtime.exclusive(stats["after"])
        raw = json.loads(
            (folder / f"{i:02}.json").read_bytes(), object_pairs_hook=unique
        )
        scores = (folder / f"{i:02}.f32").read_bytes()
        runs = audit.audit(raw, scores, job, roots, plans, anchors)
        if binary:
            replay(binary, s.boards.encode(roots), job, raw, scores)
        records.append((tables.metrics(raw, stats, samples, i, runs), runs))
    output = tables.summary(records)
    output["anchors"] = check_anchors(model, anchors)
    output["collection"] = [
        {
            "preparation_ns": status["features_ns"],
            "stage_ns": status["stage_ns"],
            "cpu_replay_ns": receipt["stop"] - receipt["start"],
            "total_ns": status["stop"] - claim["start"],
            "samples": len(samples),
            "raw_rows": len(status["samples"]),
            "monitor": status["monitor"]["state"],
        }
    ]
    return {
        "records.sha256": inventory,
        **{name + ".tsv": tables.render(rows) for name, rows in output.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", required=True, type=Path)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument(
        "--replay",
        type=Path,
        help="optional trusted local worker for CPU search replay",
    )
    cli.add_argument(
        "--output", type=Path, help="write derived tables to a new directory"
    )
    cli.add_argument("--fresh", action="store_true")
    opts = cli.parse_args()
    sealed = (s.HERE / "records.sha256").is_file() and not opts.fresh
    d.check(sealed or opts.output is not None, "choose a new output folder")
    out = rebuild(opts.records, opts.input, sealed, opts.fresh, opts.replay)
    if opts.output:
        opts.output.mkdir()
    for name, data in out.items():
        if sealed:
            d.check(data == (s.HERE / name).read_bytes(), f"changed {name}")
        if opts.output:
            d.write(opts.output / name, data)
    print(out["decision.tsv"].decode(), end="")
