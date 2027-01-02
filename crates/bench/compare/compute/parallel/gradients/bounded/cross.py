"""Replay original board draws and generated envelopes in Rust, including rejections."""

import argparse
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from label import HERE, backup

# isort: split
from records import HIGH, LOW, read, reveal
from simulate import draw

# isort: split
from plans import Tape
from positions import Q, expect


class Words:
    def __init__(self, tape):
        self.tape = tape
        self.raw = []

    def randrange(self, n):
        z = self.tape.randrange(n)
        limit = 1 << 128
        expect(0 <= z < n < limit, "range")
        if limit % n:
            self.raw.extend((0, 0))
        # Pick an accepted representative, even if n is close to 2**128.
        x = z if z >= limit % n else z + n
        expect(limit % n <= x < limit and x % n == z, "representative")
        self.raw.extend(divmod(x, 1 << 64))
        return z


def case(p, lo, hi, k, answers, tape, lists=None):
    words = Words(tape)
    plan = draw.plan([x * lo for x in p], [x * hi for x in p], k, words)
    expect(lists is None or plan.lists == lists, "original plan")
    paid = {i: answers[i] for i in plan.needs}
    exact = draw.evaluate(plan, {i: p[i] * m for i, (m, _) in paid.items()}, words)
    _, value = backup(plan, p, lo, hi, {i: (m, q / Q) for i, (m, q) in paid.items()})
    data = [lo, hi, k, len(p), *p]
    for row in plan.lists:
        data.extend((len(row), *row))
    data.append(len(paid))
    for i, (m, q) in paid.items():
        data.extend((i, m, q + Q))
    data.extend((len(words.raw), *words.raw))
    return " ".join(map(str, data)), value, exact.winners


def examples(records):
    rng = random.Random(39074)
    for _ in range(128):
        p = [rng.randrange(1, 10**12) for _ in range(rng.randrange(1, 31))]
        lo = rng.randrange(1, 40)
        hi = rng.randrange(lo + 1, 257)
        answers = {
            i: (
                rng.choice((lo, hi, rng.randint(lo, hi))),
                rng.choice((-Q, Q, rng.randint(-Q, Q))),
            )
            for i in range(len(p))
        }
        yield case(p, lo, hi, rng.randint(2, 6), answers, rng)
    mx = 2**64 - 1
    yield case([mx - 1, 1], mx // 2, mx, 4, {0: (mx, -Q), 1: (mx // 2, Q)}, rng)
    if records is not None:
        for group, key in reveal().items():
            for r in read(records, group, key)[0]:
                tape = Tape(key, "tickets", r.game, len(r.moves))
                yield case(r.prior, LOW, HIGH, 4, r.sparse()["answers"], tape, r.lists)


def check(cases):
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "check"
        cmd = ["rustc", "--edition=2024", "-Dwarnings", HERE / "check.rs", "-o", exe]
        subprocess.run([*cmd, "--test"], check=True)
        subprocess.run([exe], check=True)
        subprocess.run([*cmd, "-O"], check=True)
        raw = "\n".join([str(len(cases)), *(x[0] for x in cases)])
        lines = subprocess.check_output([exe], input=raw, text=True).splitlines()
    gap = 0.0
    for line, (_, expected, winners) in zip(lines, cases, strict=True):
        value, *ids = line.split()
        expect(tuple(map(int, ids)) == winners, "different draw")
        diff = abs(float(value) - expected)
        expect(diff < 1e-11, "different scalar")
        gap = max(gap, diff)
    print("packets", len(cases), "maximum absolute backup difference", gap)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, help="also replay all 240 served draws")
    args = cli.parse_args()
    check(list(examples(args.records)))
