"""Replay only the paid outcomes in the two wait panels."""

import argparse
import lzma
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wait"))
import prepare
from analysis import require, table
from report import BANDS6, interval, severe


def build(tmp, tests=False):
    require(
        prepare.inventory() == (prepare.HERE / "source.sha256").read_text(),
        "wait inputs",
    )
    # Stage the measured modules and expose the last Bellman scores in private copies.
    prepare.build(tmp, tests=True)
    model = tmp / "model.rs"
    source = prepare.edit(
        model.read_text(), "pub struct Plan {", "pub struct Plan { q: Vec<f64>,"
    )
    source = prepare.edit(
        source, "plan.repaired = x;", "plan.repaired = x; plan.q = q;"
    )
    model.write_text(source + '\n#[path="replay.rs"]\npub mod replay;\n')
    shutil.copyfile(HERE / "replay.rs", tmp / "replay.rs")
    main = tmp / "main.rs"
    source = prepare.edit(
        main.read_text(), "fn main()", "#[allow(dead_code)] fn original()"
    )
    main.write_text(source + "\nfn main() {model::replay::run()}\n")
    exe = tmp / "replay"
    flags = ["--test"] if tests else ["-O", "-Ccodegen-units=1"]
    subprocess.run(
        ["rustc", "--edition=2024", "-Dwarnings", *flags, main, "-o", exe], check=True
    )
    return exe


def panels(exe, records):
    digests = {
        name: key
        for key, name in (
            line.split()
            for line in (prepare.HERE / "records.sha256").read_text().splitlines()
        )
    }
    for phase in prepare.BLIND:
        name = phase + ".txt.xz"
        sealed = (records / name).read_bytes()
        require(prepare.prior.digest(sealed) == digests[name], "wait archive")
        yield subprocess.check_output([exe], input=lzma.decompress(sealed))


class Score(NamedTuple):
    policy: str
    trap: int
    reward: float
    goal: float
    fall: float


ORDERS = ("Original", "EqualCount", "Exact", "Low", "High")
ARMS = (("B", "B"), ("Menu", "Anchor"), ("Check", "Both"))


def read(raw, blocks):
    stream = iter(raw.decode("ascii").splitlines())
    for index in range(6 * blocks):
        scores = {}
        counts = {}
        for cap in (0, 4, 2):
            for arm, anchored in ARMS[:1] if not cap else ARMS[1:]:
                i, c, method, probes, exits, kept = next(stream).split()
                require((int(i), int(c), method) == (index, cap, arm), "arm")
                if arm == "Check":
                    counts[cap] = int(probes), int(exits), int(kept)
                for name in (arm, anchored, "Late", "Mask", "Flat") if cap else (arm,):
                    versions = ORDERS if name in (arm, anchored) else ORDERS[:1]
                    for j, version in enumerate(versions):
                        tag, pos, digits, trap, reward, goal, fall = next(
                            stream
                        ).split()
                        require((tag, int(pos)) == (name, j), "order")
                        key = name if name in (arm, anchored) else name + arm
                        scores[cap, key, version] = Score(
                            digits, int(trap), float(reward), float(goal), float(fall)
                        )
                    if versions == ORDERS:
                        require(
                            scores[cap, key, "Low"] == scores[cap, key, "Original"]
                            and scores[cap, key, "High"] == scores[cap, key, "Exact"],
                            "different tie after rounding",
                        )
        yield index % 6, scores, counts
    require(next(stream, None) is None, "unexpected task")


def contrasts(cap):
    for version in ORDERS[:3]:
        if cap == 0:
            yield version, "B", "B"
        else:
            yield version, "Anchor", "Menu"
            yield version, "Both", "Anchor"
            yield version, "Check", "Menu"
            if version == "Exact":
                for method in ("Menu", "Anchor", "Check", "Both"):
                    yield version, method, method
    if cap:
        for tag in ("Late", "Mask", "Flat"):
            yield "Original", tag + "Check", tag + "Menu"
        for arm, anchor in ARMS[1:]:
            yield "Original", "Late" + arm, anchor
            yield "Original", "Late" + arm, "Mask" + arm
            yield "Original", "Flat" + arm, "Late" + arm


def changed(a, b):
    return abs(a.reward - b.reward) > 1e-9


def paired(delta, width):
    # Keep all five known tasks of a block together.
    return interval([fmean(delta[i : i + width]) for i in range(0, len(delta), width)])


def coverage(group, cap, width):
    totals = [0] * 11
    effects = []
    for _, score, counts in group:
        n, exits, kept = counts[cap]
        a, b = (score[cap, m, "Original"] for m in ("Both", "Anchor"))
        require(n or a == b, "change outside checks")
        diff = changed(a, b)
        row = (
            n > 0,
            n,
            exits > 0,
            exits,
            kept > 0,
            kept,
            a.policy != b.policy,
            diff,
            diff and exits > 0,
            diff and kept > 0,
            diff and a.reward < b.reward,
        )
        totals = [x + y for x, y in zip(totals, row, strict=True)]

        def gain(prefix, score=score):
            return (
                score[cap, prefix + "Check", "Original"].reward
                - score[cap, prefix + "Menu", "Original"].reward
            )

        late = gain("Late")
        effects.append(
            (a.reward - b.reward - late, late - gain("Mask"), gain("Flat") - late)
        )
    return totals + [
        x for deltas in zip(*effects, strict=True) for x in paired(deltas, width)
    ]


def compare(group, cap, width, version, left, right):
    pairs = [
        (
            band,
            s[cap, left, version],
            s[cap, right, version if left != right else "Original"],
        )
        for band, s, _ in group
    ]
    delta = [a.reward - b.reward for _, a, b in pairs]
    half = len(pairs) // 2
    return [
        sum(a.policy != b.policy for _, a, b in pairs),
        sum(changed(a, b) for _, a, b in pairs),
        sum(a.trap for _, a, b in pairs),
        sum(b.trap for _, a, b in pairs),
        sum(a.trap > b.trap for _, a, b in pairs),
        sum(a.trap < b.trap for _, a, b in pairs),
        sum(severe(a, k) > severe(b, k) for k, a, b in pairs),
        sum(severe(a, k) < severe(b, k) for k, a, b in pairs),
        *paired(delta, width),
        fmean(a.goal - b.goal for _, a, b in pairs),
        fmean(a.fall - b.fall for _, a, b in pairs),
        *(
            sum(a.trap - b.trap for _, a, b in panel)
            for panel in (pairs[:half], pairs[half:])
        ),
        fmean(delta[:half]),
        fmean(delta[half:]),
    ]


def summarize(streams, blocks=512):
    tasks = [t for raw in streams for t in read(raw, blocks)]
    require(len(tasks) == 12 * blocks, "two panels required")
    summary = [
        [
            "cap",
            "band",
            "tasks",
            "order",
            "left",
            "right",
            "policy",
            "changed",
            "left_traps",
            "right_traps",
            "added",
            "removed",
            "new_severe",
            "saved_severe",
            "reward",
            "lo",
            "hi",
            "goal",
            "fall",
            "traps1",
            "traps2",
            "reward1",
            "reward2",
        ]
    ]
    probes = [
        [
            "cap",
            "band",
            "tasks",
            "triggered",
            "probes",
            "exit_tasks",
            "exits",
            "clean_tasks",
            "clean_exits",
            "policy",
            "changed",
            "changed_exit",
            "changed_clean",
            "losses",
            "discount",
            "discount_lo",
            "discount_hi",
            "departure",
            "departure_lo",
            "departure_hi",
            "flat",
            "flat_lo",
            "flat_hi",
        ]
    ]
    for cap in (0, 4, 2):
        for i, band in enumerate((*BANDS6, "Known")):
            group = tasks[i::6] if i < 6 else [t for t in tasks if t[0] < 5]
            key = cap, band, len(group)
            width = 5 if band == "Known" else 1
            if cap:
                probes.append((*key, *coverage(group, cap, width)))
            for contrast in contrasts(cap):
                summary.append(
                    (*key, *contrast, *compare(group, cap, width, *contrast))
                )
    return {"summary.tsv": table(summary), "coverage.tsv": table(probes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        tables = summarize(panels(build(Path(tmp)), args.records))
    for name, text in tables.items():
        require((HERE / name).read_text() == text, f"changed {name}")
    print("Verified both wait panels and the order and price comparisons.")


if __name__ == "__main__":
    main()
