"""Validate frozen teacher and student evidence before comparing returns."""

import argparse
import csv
import gzip
import hashlib
import json
import lzma
import math
import sys
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
TASKS = {"Cart": 2, "Pendulum": 3}
VIEWS = ("Position", "History", "Full")
ARMS = ("Policy", "Longer", "Motion", "Shuffled", "Position")
TRAIN = 2048
TEST = 512
STARTS = 32
BATCH = 32


def estimate(delta):
    return f"{fmean(delta):+.3f} ± {stdev(delta) / math.sqrt(len(delta)):.3f}"


def rewards(row):
    return row["score"]["rewards"]


def table(headings, rows):
    def render(items):
        return "| " + " | ".join(str(x) for x in items) + " |"

    return "\n".join(
        [
            render(headings),
            render(["---"] + ["---:"] * (len(headings) - 1)),
            *(render(row) for row in rows),
        ]
    )


def require(condition, label):
    if not condition:
        raise ValueError(label)


def run(description, folder, read, tables, write_rows, switch="pairs"):
    """Replay a complete study before printing its tables or exporting rows."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--raw")
    parser.add_argument("--readme", action="store_true")
    parser.add_argument(f"--{switch}", action="store_true", dest="rows")
    args = parser.parse_args()
    data = read(args.raw)
    rendered = list(tables(data))
    if args.readme:
        chunks = (folder / "README.md").read_text().strip().split("\n\n")
        saved = [x for x in chunks if x.startswith("|")]
        require(len(saved) == len(rendered), "wrong table count")
        for i, (x, y) in enumerate(zip(saved, rendered, strict=True), 1):
            require(x == y, f"stale table {i}")
    if args.rows:
        write_rows(data, csv.writer(sys.stdout, lineterminator="\n"))
    else:
        print("\n\n".join(rendered))


def count(n, low, high):
    require(type(n) is int and low <= n <= high, (n, low, high))


def number(x):
    require(type(x) in (float, int) and math.isfinite(x), x)
    return x


def objects(rows, field, expected):
    require(len(rows) == len(expected), field)
    out = {row[field]: row for row in rows}
    require(set(out) == set(expected), (field, list(out)))
    return out


def score(task, row):
    steps, rewards = row["steps"], row["rewards"]
    require(len(steps) == len(rewards) == STARTS, "missing starts")
    if task == "Cart":
        for n, x in zip(steps, rewards, strict=True):
            count(n, 1, 500)
            require(number(x) == n, "unit rewards")
        count(row["limits"], 0, steps.count(500))
    else:
        for n, x in zip(steps, rewards, strict=True):
            count(n, 200, 200)
            require(number(x) <= 0, "pendulum reward")
        count(row["limits"], STARTS, STARTS)
    return sum(steps)


def work(row, roots, budget=128, *, max_rows=BATCH):
    count(row["roots"], roots, roots)
    count(row["initial_batches"], math.ceil(roots / BATCH), roots)
    count(row["transitions"], roots, budget * roots)
    count(
        row["recurrent_batches"],
        math.ceil(row["transitions"] / max_rows),
        row["transitions"],
    )


def teacher(task, data, n):
    work(data["counts"], n)
    require(len(data["actions"]) == TASKS[task], "class balance")
    for k in data["actions"]:
        count(k, 0, n)
    require(sum(data["actions"]) == n, "missing recommendations")
    row = data["paths"]
    for field in ["equal_q", "lower_q", "shorter"]:
        count(row[field], 0, n)
    count(row["visits"], n, 128 * n)
    require(len(row["q"]) == len(row["length"]) == 2, "action comparison")
    for q, length in zip(row["q"], row["length"], strict=True):
        require(1 <= number(length) <= 16, "discounted path length")
        if task == "Cart":
            require(abs(number(q) - length) <= 1e-10, "unit length")
        else:
            require(number(q) <= 0, "positive cost return")
    for key in ("shift_residual", "reward_residual", "unit_residual"):
        require(number(row[key]) >= 0, key)
        if task == "Cart" or key != "unit_residual":
            require(row[key] < 1e-10, key)


def curve(width, arm):
    name = arm["arm"]
    head = name not in {"Policy", "Longer"}
    epochs = 12 * (6 + width) // (4 + width) if name == "Longer" else 12
    count(arm["epochs"], epochs, epochs)
    updates = epochs * TRAIN // BATCH
    count(arm["updates"], updates, updates)
    macs = epochs * TRAIN * (4 + width + 2 * head) * 32
    count(arm["training_macs"], macs, macs)
    expected = [4, 8, 12] + ([epochs] if epochs > 12 else [])
    for check, epoch in zip(arm["curve"], expected, strict=True):
        count(check["epoch"], epoch, epoch)
        metrics = check["metrics"]
        count(metrics["correct"], 0, TEST)
        require(number(metrics["ce"]) >= 0, "negative cross entropy")
        if head:
            require(number(metrics["mse"]) >= 0, "negative squared error")
        else:
            require(metrics["mse"] is None, "policy-only auxiliary metric")


def checked(folder, name):
    payload = (folder / name).read_bytes()
    digest, target = (folder / (name.split(".")[0] + ".sha256")).read_text().split()
    require(target == name and hashlib.sha256(payload).hexdigest() == digest, name)
    return payload


def panel(folder, start, validate, raw=None, *, xz=False, name="blocks"):
    checked(folder, "protocol.md")
    if xz:
        data = lzma.decompress(checked(folder, f"{name}.jsonl.xz"))
    else:
        data = gzip.decompress(checked(folder, f"{name}.jsonl.gz"))
    if raw:
        require(Path(raw).read_bytes() == data, "different process output")
    blocks = {}
    for line in data.splitlines():
        block = json.loads(line)
        task, seed = block["task"], block["seed"]
        require("error" not in block, (task, seed, block.get("error")))
        key = task, seed
        require(key not in blocks, key)
        count(seed, 0, 2**64 - 1)
        validate(task, block)
        blocks[key] = block
    expected = {
        (t, start + 10_000 * i + 100 * b) for i, t in enumerate(TASKS) for b in range(8)
    }
    require(set(blocks) == expected, "incomplete matched design")
    return {
        t: [v for (name, _), v in sorted(blocks.items()) if name == t] for t in TASKS
    }


def validate_motion(task, block):
    labels = block["labels"]
    for name, n in [("train", TRAIN), ("diagnostic", TEST), ("reversed", TEST)]:
        teacher(task, labels[name], n)
    count(labels["switches"], 0, TEST)
    score(task, block["uniform"])
    roots = score(task, block["teacher"]["score"])
    work(block["teacher"]["work"], roots)
    students = objects(block["students"], "view", VIEWS)
    for view, entry in students.items():
        arms = objects(entry["arms"], "arm", ARMS)
        for arm in arms.values():
            score(task, arm["score"])
            curve(TASKS[task], arm)
        require(arms["Policy"]["curve"] == arms["Longer"]["curve"][:3], "shared prefix")
        students[view] = arms
    block["students"] = students


def read(raw=None):
    return panel(HERE, 36_000_000, validate_motion, raw)
