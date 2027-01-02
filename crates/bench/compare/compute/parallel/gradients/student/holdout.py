"""Collect the two fresh groups after locking the comparison and all weights."""

import argparse
import gzip
import json
import shutil
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from data import HERE

# isort: split
from engine import Engine
from plans import GAMES, TURNS, at, legal
from positions import MODEL, checksum, encode, expect, signed
from records import Menu
from replay import Ledger, device, histories, state, verify_job
from screen import WARM, generate, inventory, measure, observe

GROUPS = ("test0", "test1")


def check_file(name):
    path = HERE / name
    for line in path.read_text(encoding="ascii").splitlines():
        digest, rel = line.split("  ")
        expect(checksum(HERE / rel) == digest, "frozen source mismatch " + rel)
    return checksum(path)


def bind(group, key, student):
    keys = (HERE / "commitments.sha256").read_text(encoding="ascii").splitlines()
    commitment = sha256(key).hexdigest()
    expect(
        len(key) == 32
        and keys[GROUPS.index(group)] == commitment + "  " + group + ".bin",
        "new group",
    )
    expect(keys[-1] == checksum(HERE / "protocol.md") + "  protocol.md", "student plan")
    models = checksum(student / "models.jsonl.gz")
    expect(
        (HERE / "models.sha256").read_text().strip() == models + "  models.jsonl.gz",
        "fit fingerprint",
    )
    return [
        commitment,
        models,
        inventory(),
        check_file("fit.sha256"),
        check_file("holdout.sha256"),
    ]


def collect(group, key, binary, model, tuning, work, student):
    signature = bind(group, key, student)
    out = student / group
    out.mkdir()
    room = work / group
    tmp = room / "data/opencltuning"
    tmp.mkdir(parents=True)
    shutil.copyfile(tuning, tmp / tuning.name)
    start = perf_counter_ns()
    with (
        observe(out) as sensor,
        Engine(binary, model, room, threads=16, batch=16) as engine,
    ):
        controls = engine.ask(WARM, policy=True, timeout=480)
        expect(engine.ask(WARM * 32, policy=True) == controls * 32, "controls")
        with gzip.open(out / "games.jsonl.gz", "xb", compresslevel=3) as sink:
            snapshots = generate(engine, key, sink)
        with gzip.open(out / "calls.jsonl.gz", "xb", compresslevel=3) as sink:
            for phase in range(len(TURNS)):
                sink.write(
                    encode(
                        measure(engine, key, snapshots, phase, range(GAMES), "dense")
                    )
                )
    expect(not sensor["sensor_early_exit"], "device monitor")
    session = {
        "group": group,
        "signature": signature,
        "binary": checksum(binary),
        "model": MODEL,
        "tuning": checksum(tuning),
        "gpu": engine.gpu,
        "stats": engine.stats,
        "control": controls,
        "waves": engine.ledger,
        "elapsed_ns": perf_counter_ns() - start,
    }
    (out / "session.json").write_bytes(encode(session))
    print(group, engine.stats, session["elapsed_ns"], flush=True)


def read(student, group, key):
    folder = student / group
    session = json.loads((folder / "session.json").read_bytes())
    expect(session["signature"] == bind(group, key, student), "binding")
    expect(session["group"] == group and session["model"] == MODEL, "model")
    ledger = Ledger(session)
    expect(len(session["control"]) == len(WARM), "warm controls")
    for w, p in session["control"]:
        state(w, p)
    ledger.read(len(WARM), True)
    ledger.read(len(WARM) * 32, True)
    for t in range(TURNS[-1] + 2):
        ledger.read(sum(t <= at(len(TURNS) - 1, g) for g in range(GAMES)), True)
    with gzip.open(folder / "games.jsonl.gz") as z:
        saved = histories(map(json.loads, z), key)
    menus = []
    with gzip.open(folder / "calls.jsonl.gz") as z:
        for h, row in zip(range(len(TURNS)), map(json.loads, z), strict=True):
            expect(row["phase"] == h and row["arm"] == "dense", "dense order")
            ledger.read(GAMES, True)
            ledger.read(sum(len(x["ids"]) for x in row["jobs"]), False)
            for g, pair, job in zip(
                range(GAMES), row["roots"], row["jobs"], strict=True
            ):
                moves, white, p = saved[g, at(h, g)]
                expect(pair == [white, p], "evaluation drift")
                verify_job(key, "dense", g, moves, p, job)
                ids = legal(p)
                expect(list(ids) == job["ids"], "complete teacher")
                menus.append(
                    Menu(
                        group,
                        h,
                        g,
                        moves,
                        tuple(p[i] for i in ids),
                        signed(white, len(moves)),
                        tuple(job["q"]),
                        (),
                    )
                )
    stats = session["stats"]
    expect(next(ledger.waves, None) is None, "extra requests")
    expect(
        0 < stats["batches"] <= stats["rows"] == 2 * ledger.count,
        "fit evaluation accounting",
    )
    return menus, {
        "group": group,
        **stats,
        "seconds": session["elapsed_ns"] / 1e9,
        **device(folder / "device.csv"),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--group", required=True, choices=GROUPS)
    for arg in ("key", "binary", "model", "tuning", "work", "student"):
        cli.add_argument("--" + arg, type=Path, required=True)
    args = cli.parse_args()
    args.key = args.key.read_bytes()
    collect(**vars(args))
