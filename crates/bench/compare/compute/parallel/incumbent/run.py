"""Chain sealed observations, deterministic actions, and timing-dependent decisions."""

import argparse
import gzip
import json
import os
import subprocess
import time
from hashlib import sha256
from pathlib import Path
from random import Random

from audit import request, require, verify
from screen import assess
from start import Plan, verify_dependencies

HERE = Path(__file__).resolve().parent
PHASES = ("develop", "transfer")


def digest(data):
    return sha256(data).hexdigest()


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n").encode()


def validate():
    verify_dependencies()
    for name in ("registration", "source"):
        content = (HERE / f"{name}.sha256").read_bytes()
        for line in content.decode().splitlines():
            fingerprint, relative = line.split()
            require(digest((HERE / relative).read_bytes()) == fingerprint, relative)
    return digest(content)


def reveal(keys, stage):
    committed = (HERE / "commitment.sha256").read_text().splitlines()
    require(
        len(committed) == 2 and committed[0][:64] != committed[1][:64], "commitments"
    )
    key = bytes.fromhex((keys / f"{stage}.seed").read_text())
    require(
        len(key) == 32
        and committed[PHASES.index(stage)] == f"{digest(key)}  {stage}.seed",
        "commitment",
    )
    return key


def inputs(key, stage):
    out = []
    binary = stage == "develop"
    for seed in range(24):

        def stream(name, i=seed):
            return Random(int(digest(key + bytes([i]) + name), 16))

        jobs = stream(b"jobs")
        capacity = stream(b"capacity")
        fractions = [capacity.randint(1, 3) for _ in range(2)]
        stages = []
        for n in (14, 18) if binary else (10, 12):
            while len(stages) < n:
                row = [(0, (0, 0))]
                for _ in range(1 if binary else 2):
                    row.append(
                        (
                            jobs.randint(1, 100),
                            (jobs.randint(1, 40), jobs.randint(1, 40)),
                        )
                    )
                stages.append(tuple(row))
            limit = tuple(
                sum(max(c[j] for _, c in row) for row in stages) * fractions[j] // 4
                for j in range(2)
            )
            out.append(Plan(limit, tuple(stages)))
    require(len(set(out)) == 48, "duplicate input")
    return out


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    require(not path.exists(), "existing observation")
    with tmp.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.rename(path)


def signatures(folder):
    return "".join(
        f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(folder.iterdir())
    )


def cycle(folder, launch=None, keys=HERE, retrained=False):
    lock = validate()
    journal = {}
    evidence = {}
    names = set()
    prior = None
    baseline = json.loads((HERE / "locks.json").read_bytes()) if retrained else None
    if launch is None and not retrained:
        require(signatures(folder) == (HERE / "records.sha256").read_text(), "archive")
    folder.mkdir(parents=True, exist_ok=True)
    require(not list(folder.glob("*.part")), "partial record")
    for phase in PHASES:
        if phase == "transfer" and not (
            phase in baseline if retrained else prior["pass"]
        ):
            break
        begin = time.perf_counter_ns()
        key = reveal(keys, phase)
        plans = inputs(key, phase)
        payload = request(plans, key)
        names.update((phase + ".gz", phase + ".json"))
        target = folder / (phase + ".gz")
        receipt = folder / (phase + ".json")
        header = {"parent": lock, "input": digest(payload), "stage": phase}
        if launch is not None and not target.is_file():
            require(not receipt.exists(), "orphan receipt")
            ready = time.perf_counter_ns()
            raw, metrics = launch(payload)
            done = time.perf_counter_ns()
            require(
                metrics["input"] == header["input"] and metrics["raw"] == digest(raw),
                "transport",
            )
            info = {
                "binding": header,
                "metrics": metrics,
                "prepare_ns": ready - begin,
                "request_ns": done - ready,
            }
            save(target, gzip.compress(encode(info) + raw, mtime=0))
        preamble, raw = gzip.decompress(target.read_bytes()).split(b"\n", 1)
        info = json.loads(preamble)
        require(
            info["binding"] == header and info["metrics"]["raw"] == digest(raw),
            "record binding",
        )
        start = time.perf_counter_ns()
        jobs = verify(raw, plans, key)
        audited = time.perf_counter_ns()
        prior = assess(jobs)
        chosen = time.perf_counter_ns()
        semantic = {**header, "decisions": digest(encode([j[0] for j in jobs]))}
        lock = digest(encode(semantic))
        journal[phase] = lock
        if retrained:
            require(baseline[phase] == lock, "reconstruction")
        content = {
            "semantic": semantic,
            "lock": lock,
            "gate": prior,
            "record": digest(target.read_bytes()),
        }
        if launch is not None and not receipt.is_file():
            save(
                receipt,
                encode(
                    {
                        **content,
                        "audit_ns": audited - start,
                        "gate_ns": chosen - audited,
                    }
                ),
            )
        observed = json.loads(receipt.read_bytes())
        require(
            observed.pop("audit_ns") > 0
            and observed.pop("gate_ns") > 0
            and observed == content,
            "stage receipt",
        )
        evidence[phase] = (plans, jobs)
        print(phase, lock, prior["early"], prior["complete"], flush=True)
    require({p.name for p in folder.iterdir()} == names, "record names")
    if retrained or launch is None:
        require(
            journal == json.loads((HERE / "locks.json").read_bytes()), "decision hashes"
        )
    return journal, evidence


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--worker", type=Path)
    cli.add_argument("--retrained", action="store_true")
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()

    def local(payload):
        raw = subprocess.check_output([args.worker.resolve(strict=True)], input=payload)
        return raw, {
            "worker": digest(args.worker.read_bytes()),
            "input": digest(payload),
            "raw": digest(raw),
        }

    if args.worker:
        require(
            args.retrained and not args.records.exists(), "fresh reconstruction only"
        )
        require(
            len(os.sched_getaffinity(0)) == 1 and os.nice(0) > 0, "one low priority CPU"
        )
    journal, evidence = cycle(
        args.records, local if args.worker else None, retrained=args.retrained
    )
    if not args.retrained:
        from tables import render

        for name, table in render(evidence):
            require((HERE / name).read_text() == table, name)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        save(args.export / "locks.json", encode(journal))
        save(args.export / "records.sha256", signatures(args.records).encode())


if __name__ == "__main__":
    main()
