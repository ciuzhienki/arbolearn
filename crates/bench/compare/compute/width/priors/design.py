"""Commit the worker, sources, and four private salts before releasing pool jobs."""

import argparse
import csv
import hashlib
import json
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
sys.path[:0] = [str(HERE), str(WIDTH), str(WIDTH / "benefit")]

from plan import BUDGETS, ROOT, WIDTHS, digest, require, sources

TASKS = ("contracts", "stock")
PANELS = {"dev": 64, "validation": 64, "blind-a": 1024, "blind-b": 1024}
FEATURES = ("entropy", "overlap")
CONTROLS = ("fixed", "original", "shift")
FAMILY = len(TASKS) * len(BUDGETS) * len(CONTROLS)


def widths(task):
    return (2, 3, 4, 6, 8, 16, WIDTHS[task])


def anchors():
    with (WIDTH / "selected.tsv").open(newline="") as src:
        rows = [
            (r["task"], int(r["B"]), r["method"])
            for r in csv.DictReader(src, delimiter="\t")
            if r["task"] in TASKS and r["chosen"] == "1"
        ]
    result = {}
    for task, budget, method in rows:
        key = task, budget
        require(key not in result, "duplicate winner")
        prior, rule, k, depth = method.split("-")
        require(prior == "mean" and int(k) in widths(task), "unexpected winner")
        result[key] = rule, int(k), int(depth)
    require(set(result) == {(t, b) for t in TASKS for b in BUDGETS}, "missing winner")
    return result


def jobs(salts, panel):
    for i in range(PANELS[panel]):
        for task in TASKS:
            data = f"priors:{salts[panel]}:{task}:{i}".encode()
            yield task, i, int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def fingerprint():
    envs = ROOT / "crates" / "envs"
    return sources(
        [
            ROOT / "Cargo.lock",
            ROOT / "Cargo.toml",
            envs / "Cargo.toml",
            *(ROOT / "src").rglob("*.rs"),
            *(envs / "src").rglob("*.rs"),
            *(WIDTH / "src").glob("*.rs"),
            *(
                WIDTH / f"{name}.py"
                for name in (
                    "plan",
                    "oracle",
                    "audit",
                    "measure",
                    "inference",
                    "benefit/evidence",
                    "benefit/run",
                )
            ),
            WIDTH / "selected.tsv",
            HERE / "main.rs",
            *HERE.glob("*.py"),
        ]
    )


def registration(salts, binary):
    require(set(salts) == set(PANELS) and len(set(salts.values())) == 4, "panel keys")
    for key in (*salts.values(), binary):
        require(
            len(key) == 64 and bytes.fromhex(key).hex() == key, "invalid digest or salt"
        )
    seeds = {seed for p in PANELS for _, _, seed in jobs(salts, p)}
    require(len(seeds) == sum(PANELS.values()) * len(TASKS), "reused pool seed")
    return {
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "source": fingerprint(),
        "binary": binary,
        "seed_sha256": {p: digest(s.encode()) for p, s in salts.items()},
    }


def save(path, text):
    with path.open("x", encoding="ascii") as stream:
        stream.write(text)


def as_json(value):
    return json.dumps(value, sort_keys=True, indent=2) + "\n"


def register(records, program, seeds):
    records.mkdir(parents=True, exist_ok=True)
    salts = (
        json.loads(seeds.read_text())
        if seeds
        else {p: secrets.token_hex(32) for p in PANELS}
    )
    data = registration(salts, digest(program.read_bytes()))
    save(records / "seeds.json", as_json(salts))
    save(records / "registration.json", as_json(data))


def read(records):
    salts = json.loads((records / "seeds.json").read_text())
    stored = json.loads((records / "registration.json").read_text())
    require(registration(salts, stored["binary"]) == stored, "changed registration")
    return salts, stored["binary"]


def lock(records):
    return {
        name: digest((records / name).read_bytes())
        for name in (
            "registration.json",
            "dev.tsv.gz",
            "validation.tsv.gz",
            "selected.tsv",
        )
    }


def verify_lock(records):
    require(
        lock(records) == json.loads((records / "frozen.json").read_text()),
        "changed selection",
    )


def release(records, panel, repeat):
    salts, binary = read(records)
    if panel.startswith("blind-"):
        verify_lock(records)
    if repeat:
        require(
            all((records / f"{p}.tsv.gz").is_file() for p in PANELS),
            "repeat before collection",
        )
        binary = digest(repeat.read_bytes())
    print("priors", panel, PANELS[panel] * len(TASKS), binary, sep="\t")
    for row in jobs(salts, panel):
        print(*row, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    init = modes.add_parser("register")
    init.add_argument("--program", type=Path, required=True)
    init.add_argument("--seeds", type=Path)
    init.set_defaults(command=register)
    issue = modes.add_parser("jobs")
    issue.add_argument("--panel", choices=PANELS, required=True)
    issue.add_argument("--repeat", type=Path)
    issue.set_defaults(command=release)
    for mode in (init, issue):
        mode.add_argument("--records", type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("command")(**args)
