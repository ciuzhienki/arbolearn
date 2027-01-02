"""Verify positions, both service paths and acquisition before producing learner input."""
# usage: python3 -BS material.py STAGE SOURCE DEST [--seed PATH]

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

from features import HERE, save

# isort: split
from plans import GAMES, TURNS, at
from positions import MODEL, checksum, encode, expect, signed
from replay import Ledger, histories, state, verify_job
from screen import WARM, inventory

BINARY = "fdfc5531135dd86067200b93120f36ffb60bed31d945e8299367fa9ece2b8c79"
TUNING = "6b63e3e0d7efebec46968ea0987b7517f6541796749bda53ff3c61e7a3b0dcad"
LEGACY = ("a0", "a1", "b0", "b1", "validation", "student/test0", "student/test1")
PANELS = {"fit": 16, "a": 8, "b": 8}


def historical(root):
    keys = {}
    if (root / "keys").is_dir():
        for group in LEGACY:
            name = Path(group).name
            keys[name] = (root / "keys" / (name + ".bin")).read_bytes()
    else:
        for sub, names in [
            ("", ("validation", "a0", "a1", "b0", "b1")),
            ("student", ("test0", "test1")),
        ]:
            lines = (root / sub / "reveal.txt").read_text().splitlines()
            keys.update(zip(names, map(bytes.fromhex, lines), strict=True))
    history = (HERE / "history.sha256").read_text().splitlines()
    expect(len(history) == 4 * len(LEGACY), "incomplete history receipt")
    for line in history:
        digest, name = line.split("  ")
        if name.startswith("keys/"):
            value = sha256(keys[Path(name).stem]).hexdigest()
        else:
            value = checksum(root / name)
        expect(value == digest, name)
    for group in LEGACY:
        yield (
            group,
            root / "records" / group,
            keys[Path(group).name],
            not group.startswith("student/"),
        )


def derive(seed, stage, j):
    expect(len(seed) == 32 and 0 <= j < PANELS[stage], "group or seed")
    return sha256(seed + f"games/{stage}/{j}".encode()).digest()


def fresh(root, seed, stage):
    for j in range(PANELS[stage]):
        name = f"{stage}-{j:02}"
        yield name, root / name, derive(seed, stage, j), True


def order(index, phase):
    return ("tickets", "dense") if (index + phase) % 2 == 0 else ("dense", "tickets")


def read(folder, group, key, paired, controls, index, target):
    meta = json.loads((folder / "session.json").read_bytes())
    expect(meta["group"] == Path(group).name and meta["model"] == MODEL, "identity")
    expect(
        meta["binary"] == BINARY and meta["tuning"] == TUNING,
        "version or device tuning",
    )
    if group not in LEGACY:
        expect(meta["binding"] == [sha256(key).hexdigest(), inventory()], "commitment")
    expect(len(meta["control"]) == len(WARM), "control size")
    for white, p in meta["control"]:
        state(white, p)
    if controls is not None:
        expect(meta["control"] == controls, "calibration drift")
    ledger = Ledger(meta)
    ledger.read(len(WARM), True)
    ledger.read(32 * len(WARM), True)
    for t in range(TURNS[-1] + 2):
        ledger.read(sum(t <= at(len(TURNS) - 1, g) for g in range(GAMES)), True)
    with gzip.open(folder / "games.jsonl.gz") as z:
        snapshots = histories(map(json.loads, z), key)
    with gzip.open(folder / "calls.jsonl.gz") as z:
        calls = [json.loads(line) for line in z]
    arms = ("tickets", "dense") if paired else ("dense",)
    schedule = [
        (h, arm)
        for h in range(len(TURNS))
        for arm in (arms if group in LEGACY else order(index, h))
    ]
    jobs = {}
    last = 0
    seen = []
    for (phase, arm), row in zip(schedule, calls, strict=True):
        expect((row["phase"], row["arm"]) == (phase, arm), "order")
        start, roots, prepare, answer, last_end = row["times"]
        expect(last <= start < roots < prepare < answer < last_end, "wave times")
        last = last_end
        ledger.read(GAMES, True, roots - start)
        ledger.read(sum(len(x["ids"]) for x in row["jobs"]), False, answer - prepare)
        for g, pair, job in zip(range(GAMES), row["roots"], row["jobs"], strict=True):
            moves, white, p = snapshots[g, at(phase, g)]
            expect(pair == [white, p], "root drift")
            verify_job(key, arm, g, moves, p, job)
            scores = dict(zip(job["ids"], job["q"], strict=True))
            expect(len(scores) == len(job["ids"]), "duplicate action")
            if paired:
                if (phase, g) in jobs:
                    first = jobs.pop((phase, g))
                    tickets, dense = (
                        (scores, first) if arm == "tickets" else (first, scores)
                    )
                    expect(tickets.items() <= dense.items(), "repeated successor drift")
                else:
                    jobs[phase, g] = scores
            if arm == "tickets":
                continue
            seen.append(sha256(encode(moves)).hexdigest())
            save(target, index, g, phase, moves, signed(white, len(moves)), p, scores)
    expect(not jobs, "incomplete pairs")
    expect(next(ledger.waves, None) is None, "unaccounted calls")
    stats = meta["stats"]
    expect(0 < stats["batches"] <= stats["rows"] == 2 * ledger.count, "wrong work")
    return seen, meta["control"]


def pack(stage, source, out, seed=None):
    print("service", inventory(), flush=True)
    if stage == "legacy":
        groups = historical(source)
        controls = None
    else:
        groups = fresh(source, seed.read_bytes(), stage)
        controls = json.loads((source / "control.json").read_bytes())
    out.mkdir(parents=True)
    hashes = []
    for j, (name, folder, key, paired) in enumerate(groups):
        path = out / f"panel-{j:02}.bin"
        with path.open("xb") as stream:
            seen, controls = read(folder, name, key, paired, controls, j, stream)
        expect(len(seen) == GAMES * len(TURNS), "menu count")
        hashes.extend(seen)
        print(name, len(seen), path.stat().st_size, checksum(path), flush=True)
    (out / "moves.sha256").write_text(
        "".join(f"{v}  {j}\n" for j, v in enumerate(hashes))
    )
    (out / "control.json").write_bytes(encode(controls))
    print(len(hashes), "histories", len(hashes) - len(set(hashes)), "repetitions")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["legacy", *PANELS])
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--seed", type=Path)
    opts = cli.parse_args()
    if (opts.stage == "legacy") != (opts.seed is None):
        cli.error("only new panels use a seed")
    pack(opts.stage, opts.source, opts.out, opts.seed)
