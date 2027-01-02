"""Compare the four development roots across concurrency, batching, and devices.

Each line aligns the same four roots. Batch size one combines four independent requests. Counts of unique positions are summed per request, so a position shared by two separate requests can count twice. Deltas are right minus left.
Peak batch size is the largest physical network call. An X request calls the network once, outside the search provider. Its last column is the mover value.
"""

import argparse
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__:
    from . import parse, plan
    from .training.source import require
else:
    import parse
    import plan
    from training.source import require

KEYS = (
    """axis left right method budget cap_left cap_right batch_left batch_right roots"""
)
SEARCH = """
action_changed counts_changed policy_changed value_changed transitions_changed depth_changed
max_count_abs max_policy_abs max_value_abs max_transitions_abs max_depth_abs
"""
WORK = """
transitions_left transitions_right terminal_left terminal_right
waves_left waves_right unique_sum_left unique_sum_right
model_rows_left model_rows_right model_rows_delta
calls_left calls_right calls_delta peak_batch_left peak_batch_right
"""
RAW = """x_f32_total x_f32_changed x_max_logit_abs x_max_value_abs"""


@dataclass
class Group:
    """One backend, method, budget, cap, and service size."""

    rows: dict = field(default_factory=dict)
    calls: list[int] = field(default_factory=list)
    waves: int = 0
    terminal: int = 0
    unique: int = 0

    def add(self, request, reply):
        raw = request.name == "X"
        subset = reply["scores" if raw else "rows"]
        indices = range(request.start, request.start + request.n)
        require(subset.keys() == set(indices), "misaligned shape reply")
        if raw:
            self.calls.append(request.n)
        else:
            self.calls.extend(reply["calls"])
            self.waves += reply["waves"]
            self.terminal += reply["terminal"]
            self.unique += reply["unique"]
        self.rows.update(subset)


def _groups(requests, replies):
    require(replies.keys() == {r.key for r in requests}, "shape reply keys")
    result = {}
    for r in requests:
        key = r.name, r.budget, r.cap, r.n
        result.setdefault(key, Group()).add(r, replies[r.key])
    return result


def _raw(a, b):
    # Rust prints f32 using the shortest decimal that round-trips. Recover those words before subtraction. Signed zeros are different words.
    different = 0
    logits = value = 0.0
    for i in range(4):
        x, y = a.rows[i], b.rows[i]
        require(len(x) == len(y) == 66, "expected 65 logits and one mover value")
        for j, (u, v) in enumerate(zip(x, y, strict=True)):
            try:
                left, right = struct.pack("<f", u), struct.pack("<f", v)
            except OverflowError as e:
                raise ValueError("score outside f32 range") from e
            different += left != right
            delta = abs(struct.unpack("<f", left)[0] - struct.unpack("<f", right)[0])
            require(math.isfinite(delta), "nonfinite score")
            if j == 65:
                value = max(value, delta)
            else:
                logits = max(logits, delta)
    return [4 * 66, different, logits, value]


def _decisions(a, b):
    changed = [0] * 6
    peaks = [0, 0.0, 0.0, 0, 0]
    for i in range(4):
        x, y = a.rows[i], b.rows[i]
        keys = x["counts"].keys()
        require(
            keys == y["counts"].keys() == x["policy"].keys() == y["policy"].keys(),
            "different legal menus",
        )
        for j, column in enumerate(
            ("action", "counts", "policy", "value", "transitions", "depth")
        ):
            changed[j] += x[column] != y[column]
        deltas = [
            max(abs(x[k][m] - y[k][m]) for m in keys) for k in ("counts", "policy")
        ]
        deltas.extend(abs(x[k] - y[k]) for k in ("value", "transitions", "depth"))
        peaks = list(map(max, peaks, deltas))
    return changed + peaks


def _pair(axis, left, right, x, y, groups):
    method, budget, cap, batch = x
    a, b = groups[left][x], groups[right][y]
    common = [axis, left, right, method, budget, cap, y[2], batch, y[3], 4]
    if method == "X":
        scores = _raw(a, b)
        search = ["NA"] * len(SEARCH.split())
        work = ["NA"] * 8
    else:
        scores = ["NA"] * len(RAW.split())
        search = _decisions(a, b)
        work = [
            sum(r["transitions"] for r in a.rows.values()),
            sum(r["transitions"] for r in b.rows.values()),
            a.terminal,
            b.terminal,
            a.waves,
            b.waves,
            a.unique,
            b.unique,
        ]
    for total in (sum, len):
        lval, rval = total(a.calls), total(b.calls)
        work.extend([lval, rval, rval - lval])
    work.extend([max(a.calls), max(b.calls)])
    return common + search + work + scores


def report(requests, cpu, gpu) -> str:
    """Return a TSV. Q differences use numerical equality of the returned f64 values."""
    require(
        requests and list(requests) == plan.shapes(requests[0].seed), "shape schedule"
    )
    groups = {"cpu": _groups(requests, cpu), "gpu": _groups(requests, gpu)}
    header = KEYS.split() + SEARCH.split() + WORK.split() + RAW.split()
    lines = ["\t".join(header)]
    for key in groups["cpu"]:
        method, budget, cap, batch = key
        pairs = [("device", "cpu", "gpu", key)]
        for device in groups:
            if batch == 1:
                pairs.append(("batch", device, device, (method, budget, cap, 4)))
            if method in ("A", *plan.FLAT, *plan.POSTERIOR) and cap in (1, 8):
                full = 128 if method == "A" else budget
                pairs.append(("cap", device, device, (method, budget, full, batch)))
        for axis, left, right, other in pairs:
            fields = _pair(axis, left, right, key, other, groups)
            require(len(fields) == len(header), "shape output columns")
            lines.append(
                "\t".join(
                    f"{x:.17f}" if isinstance(x, float) else str(x) for x in fields
                )
            )
    return "\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "shape", type=Path, help="directory containing cpu and winograd records"
    )
    cli.add_argument("--gpu", choices=("winograd", "cuda"), default="winograd")
    options = cli.parse_args()
    folder = options.shape
    boards = [
        tuple(map(int, line.split()))
        for line in (folder / "panels/dev-a.txt").read_bytes().splitlines()
    ]
    commands = (folder / "cpu/commands.txt").read_bytes()
    first = commands.splitlines()[:1]
    require(first and len(first[0].split()) == 8, "missing first shape command")
    requests = plan.shapes(int(first[0].split()[6]))
    ordered = [r.command for r in requests]
    require(commands == ("\n".join(ordered) + "\n").encode("ascii"), "CPU commands")
    require(
        (folder / options.gpu / "commands.txt").read_bytes() == commands, "GPU commands"
    )
    cpu, gpu = [
        parse.read(folder / device / "transcript.tsv", boards, ordered)[1]
        for device in ("cpu", options.gpu)
    ]
    sys.stdout.write(report(requests, cpu, gpu))


if __name__ == "__main__":
    main()
