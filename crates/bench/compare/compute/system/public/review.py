# usage: python3 -BS review.py --records DIR [--sources]
"""Recompute a deterministic DQN target and Huber loss from the input bits."""

import argparse
import hashlib
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(1, str(HERE.parent))
from single.arithmetic import dot, number, rounded

USAGE = "python3 -BS review.py --records DIR [--sources]"
ARCHES = ("aarch64", "x86_64")
BUILDS = ("default", "fast")
H = Fraction(1, 2**51)
MODES = [(rule, reduced) for rule in ("Dqn", "Double") for reduced in ("false", "true")]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def choices():
    e = Fraction(1, 2**23)
    fused, split = dot(
        [rounded(Fraction(1)), rounded((1 + e) / 16)],
        [rounded(Fraction(1, 16)), rounded(e - 1)],
    )
    require((number(fused), number(split)) == (2 * H, 0), "invalid input")
    return {fused, split}


def backup(rule, score, displacement):
    """Evaluate the selected action with the frozen network."""
    require(score in choices(), "unexpected projection")
    shift = number(displacement)
    require(Fraction(1, 10) < shift < Fraction(3, 20), "invalid first Adam step")
    if rule == "Double" and number(score) > H:
        y = rounded(number(score) - shift)
    else:
        y = rounded(H)
    error = number(rounded(H - number(y)))
    quadratic = number(rounded(error * error / 2))
    # The tensor and sparse paths may divide by three or multiply by its reciprocal.
    return y, {
        rounded(quadratic / 3),
        rounded(quadratic * number(rounded(Fraction(1, 3)))),
    }


def words(fields):
    require(all(re.fullmatch("[0-9a-f]{8}", word) for word in fields), "invalid word")
    return [int(word, 16) for word in fields]


def check(text, fast, *, recorded=False):
    """Allow either effective rounding for each shape. Check its consequences."""
    rows = [line.split("\t") for line in text.splitlines()]
    require(len(rows) == (6 if fast else 4), "incomplete program")
    movements = []
    for row, (rule, reduced) in zip(rows[:4], MODES, strict=True):
        require(len(row) == 13 and row[:3] == ["dqn", rule, reduced], "wrong mode")
        c, q, one, two, a, b, left, right = words(row[3:11])
        require(number(q) == H, "wrong constant action")
        for score, target, loss in [(one, a, left), (two, b, right)]:
            expected, possible = backup(rule, score, c)
            require(target == expected, "incorrect frozen target")
            require(loss in possible, "incorrect Huber loss")
        # With three inactive hidden vectors only the output bias can move.
        require(row[11] == str(int(a != b)), "unexpected changed weights")
        require(row[12] == "10", "missing restored update")
        movements.append((one != two, a != b, left != right, int(row[11])))
    projected = words(rows[2][3:7])
    plans = []
    for i, row in enumerate(rows[4:]):
        require(len(row) == 7 and row[:2] == ["plan", str(i)], "wrong plan")
        c, one, two, loss = words(row[2:6])
        require({one, two} <= choices(), "invalid plan prediction")
        require(row[2:5] == rows[4][2:5], "inconsistent plan projection")
        if recorded:
            require(
                [c, one, two] == [projected[0], *projected[2:]],
                "recorded plan disagrees with ordinary Double DQN",
            )
        _, possible = backup("Double", (one, two)[i], c)
        require(loss in possible and row[6] == "6", "incorrect plan loss or step count")
        plans.append(loss)
    return movements, plans


def inventory(folder, name):
    seen = set()
    for line in (HERE / name).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        require(
            rel not in seen
            and not Path(rel).is_absolute()
            and ".." not in Path(rel).parts,
            "invalid inventory",
        )
        path = folder / rel
        require(path.is_file() and not path.is_symlink(), f"missing {rel}")
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"changed {rel}"
        )
        seen.add(rel)
    return seen


def review(folder, sources=False):
    names = {f"{arch}-{mode}.tsv" for arch in ARCHES for mode in BUILDS}
    require(folder.is_dir() and not folder.is_symlink(), "missing public records")
    require({p.name for p in folder.iterdir()} == names, "incomplete or extra records")
    require(inventory(folder, "records.sha256") == names, "wrong record inventory")
    if sources:
        checked = inventory(ROOT, "source.sha256")
        required = {
            str((HERE / name).relative_to(ROOT))
            for name in (
                "probe.rs",
                "run.py",
                "review.py",
                "test_review.py",
                "protocol.md",
            )
        }
        required.update(
            {
                "crates/burn/src/dqn/_batch.rs",
                "crates/burn/bench/q_control/plan/cpu/decision.rs",
                "crates/bench/compare/compute/system/single/arithmetic.py",
            }
        )
        require(
            required <= checked,
            "missing sources",
        )
    table = [
        "arch\tmatched_modes\tonline_choice_changes\ttarget_changes\tloss_changes\tchanged_weights\tplan_loss_change\trestored_both_builds"
    ]
    for arch in ARCHES:
        left, right = [(folder / f"{arch}-{mode}.tsv").read_text() for mode in BUILDS]
        moves, _ = check(left, False)
        also, plan = check(right, True, recorded=True)
        require(
            moves == also and right.startswith(left), "different public build outcomes"
        )
        counts = [sum(column) for column in zip(*moves, strict=True)]
        data = [
            arch,
            len(moves),
            *counts,
            int(plan[0] != plan[1]),
            len(moves) * 20 + 12,
        ]
        table.append("\t".join(map(str, data)))
    return "\n".join(table) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--sources", action="store_true")
    args = cli.parse_args()
    result = review(args.records, args.sources)
    require((HERE / "summary.tsv").read_bytes() == result.encode(), "changed summary")
    print(result, end="")
