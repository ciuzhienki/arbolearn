"""Audit the measured draw independently after the freeze.

This second reader uses no study modules. It reconstructs all seven tables from archived rows and computes products with exact fractions.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAMES = ("othello", "hex")
LAWS = [
    "plain",
    "other",
    "rim",
    "neighbors",
    "near",
    "local",
    "weak",
    "inside",
    "diagonal",
    "pressure",
]
ENDPOINTS = ["rate", "first", "tuned", "plain", "other"]
EVENTS = ["games", "short", "early", "by8", "by16", "late", "silent", "alerts"]
WORK = ["plies", "opportunities", "features", "rim_sets", "updates", "standalone_ns"]
TIMELY = EVENTS.index("by16")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stream(salt, game, index):
    stem = f"alarm:{salt}:{game}:{index}:"
    return tuple(
        int(sha((stem + t).encode())[:16], 16) for t in ("seat", "onset", "tape")
    )


def registration(path):
    if not __debug__:
        raise RuntimeError("This audit requires Python assertions")
    assert (
        sha((path / "registration.json").read_bytes())
        == "97019fc73e4cb9a8e9481fd4310ae64577596b444469172248c75c82db3768d4"
    )
    assert (
        sha((path / "frozen.json").read_bytes())
        == "89dbee31d2b45eb9efc253d2d31c8d6660a106fc8e387a35858bd57b2a622314"
    )
    for name, digest in json.loads((path / "frozen.json").read_bytes()).items():
        assert sha((path / name).read_bytes()) == digest
    for line in (HERE / "records.sha256").read_text().splitlines():
        digest, name = line.split("  ")
        assert sha((path / name).read_bytes()) == digest
    salts = json.loads((path / "seeds.json").read_bytes())
    reg = json.loads((path / "registration.json").read_bytes())
    assert {k: sha(s.encode()) for k, s in salts.items()} == reg["salts"]
    words = set()
    for panel, salt in salts.items():
        for game in range(2):
            for index in range(2048 if panel == "tune" else 4096):
                words.update(stream(salt, game, index))
    assert len(words) == 61440 and min(words) >= 2**33
    return salts


def table(name, columns, expected):
    with (HERE / name).open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    result = {tuple(row[k] for k in columns.split()): row for row in rows}
    assert len(result) == len(rows) == expected, name
    return result


def product_passes(values, margin):
    factors = Counter(values)
    return (
        math.prod((1 + (Fraction(x, 6) - margin) / 2) ** n for x, n in factors.items())
        > 200
    )


def verify_tests(changes):
    for (game, endpoint), row in table("tests.tsv", "game test", 10).items():
        a, b = (changes[p, game, endpoint] for p in ("a", "b"))
        values = a + b
        assert len(a) == len(b) == 4096 and len(values) == 8192
        null = endpoint in ("plain", "other")
        sign = -1 if null else 1
        for field, sub in (("a", a), ("b", b), ("mean", values)):
            assert math.isclose(
                float(row[field]), sign * sum(sub) / (6 * len(sub)), rel_tol=1e-9
            )
        for key, s in (("positive", 1), ("negative", -1)):
            assert int(row[key]) == sum(sign * s * x > 0 for x in values)
        margin = Fraction("-0.05" if null else "0.5" if endpoint == "rate" else "0.005")
        assert margin == sign * Fraction(row["margin"])
        assert ("upper" if null else "lower") == row["side"]
        limit = sign * Fraction(row["bound"])
        assert product_passes(values, limit)
        assert not product_passes(values, limit + Fraction("0.0001"))
        same_side = all(Fraction(sum(z), 6 * len(z)) > margin for z in (a, b))
        assert int(row["passed"]) == (product_passes(values, margin) and same_side)


def measurements(fields, seat, c, work):
    duration, prepare, update = map(int, fields[6:9])
    path = bytes.fromhex(fields[9])
    detail = bytes.fromhex(fields[10]) if fields[10] != "-" else b""
    plies = detail[::2]
    legal = detail[1::2]
    size = len(plies)
    assert size == len(legal) and all(j % 2 == seat for j in plies)
    times = bytes.fromhex(fields[11])
    clocks = list(map(int, fields[12:]))
    assert len(times) == len(clocks) == 11
    work.update(
        games=1,
        plies=len(path),
        opportunities=size,
        features=4 * sum(legal),
        standalone_ns=sum(clocks),
        elapsed_ns=duration,
        prepare_ns=prepare,
        update_ns=update,
    )
    results = []
    for j, alarm in enumerate(times):
        stop = alarm or size
        start = j if j < 9 else 0
        used = legal[start:stop]
        features = 4 * sum(used) if j != 10 else 0
        border = len(used) if j == 10 else 0
        updates = len(used) * (1 if j == 10 else 16)
        work["replay_features"] += features
        work["updates"] += updates
        work["rim_sets"] += border
        results.append(
            (
                1,
                size < c + 16,
                0 < alarm <= c,
                0 < alarm - c <= 8,
                0 < alarm - c <= 16,
                alarm > c + 16,
                alarm == 0,
                alarm != 0,
                plies[stop - 1] + 1 if alarm else len(path),
                stop,
                features,
                border,
                updates,
                clocks[j],
            )
        )
    # Match the public path up to the first potentially different move, the size of its legal set, and each detector's earlier crossing.
    end = plies[c] if size > c else len(path)
    prefix = (path[:end], detail[: 2 * c + 2], tuple(t if t <= c else 0 for t in times))
    return results, prefix, len(path), size, times[9]


def add(totals, row):
    for k, x in enumerate(row):
        totals[k] += x


class Recount:
    def __init__(self):
        self.scores = defaultdict(lambda: [0] * (len(EVENTS) + len(WORK)))
        self.work = defaultdict(Counter)
        self.issues = {}
        self.intact = Counter()
        self.changes = defaultdict(list)
        self.choices = {}

    def group(self, source, panel, game, index, inputs):
        seat, c, tape = inputs
        seat %= 2
        c %= 9
        name = GAMES[game]
        votes = [0] * 5
        plain = None
        for rule in range(2, 8) if panel == "tune" else range(10):
            fields = next(source).split()
            assert tuple(map(int, fields[:6])) == (game, index, rule, seat, c, tape)
            rows, prefix, count, size, alarm = measurements(
                fields, seat, c, self.work[panel, name]
            )
            if panel == "tune":
                for start, row in enumerate(rows[:9]):
                    add(self.scores[panel, name, start], row)
                continue
            law = LAWS[rule]
            if rule == 0:
                plain = prefix
            if rule in (8, 9):
                assert prefix == plain
                self.intact[name, law, c] += 1
            for method, j in (
                ("mix", 9),
                ("rim", 10),
                ("first", 0),
                ("tuned", self.choices[name]),
            ):
                add(self.scores[panel, name, law, method], rows[j])
                add(self.scores["both", name, law, method], rows[j])
            kind = "false" if rule < 2 and alarm else None
            if rule >= 2:
                if 0 < alarm <= c:
                    kind = "early"
                elif not rows[9][TIMELY]:
                    kind = "short" if size < c + 16 else "miss"
            if kind:
                self.issues.setdefault(
                    (name, law, kind), (panel, index, c, count, size, alarm)
                )
            if 2 <= rule <= 7:
                gain = rows[9][TIMELY]
                votes[0] += gain
                votes[1] += gain - rows[0][TIMELY]
                votes[2] += gain - rows[self.choices[name]][TIMELY]
            if rule < 2:
                votes[3 + rule] = -6 * int(bool(alarm))
        if panel != "tune":
            for key, value in zip(ENDPOINTS, votes, strict=True):
                self.changes[panel, name, key].append(value)

    def read(self, path, panel, salt):
        with gzip.open(path / (panel + ".txt.gz"), "rt", encoding="ascii") as f:
            for g in range(2):
                for i in range(2048 if panel == "tune" else 4096):
                    self.group(f, panel, g, i, stream(salt, g, i))
            assert not f.readline()

    def tune(self):
        selected = table("selected.tsv", "game start", 18)
        for game in GAMES:
            best = max(range(9), key=lambda j: self.scores["tune", game, j][TIMELY])
            self.choices[game] = best
            for j in range(9):
                row = selected[game, str(j)]
                assert [int(row[k]) for k in EVENTS + WORK] == self.scores[
                    "tune", game, j
                ]
                assert int(row["chosen"]) == (j == best)
        for (game, scope), row in table("tuning.tsv", "game scope", 6).items():
            assert scope in ("all", "extra", "selected")
            indices = [
                j
                for j in range(9)
                if scope == "all"
                or ((j == self.choices[game]) == (scope == "selected"))
            ]
            for field in ["games", *WORK]:
                col = (EVENTS + WORK).index(field)
                assert sum(self.scores["tune", game, j][col] for j in indices) == int(
                    row[field]
                )

    def verify(self):
        assert sum(self.intact.values()) == 32768 and len(self.intact) == 36
        for key, row in table("cases.tsv", "game law kind", len(self.issues)).items():
            assert self.issues[key] == (
                row["panel"],
                *(
                    int(row[n])
                    for n in ("stream", "onset", "plies", "opportunities", "alarm")
                ),
            )
        for key, row in table("quality.tsv", "game law method", 80).items():
            counts = self.scores[("both", *key)]
            assert counts[0] == 8192
            assert counts[: len(EVENTS)] == [int(row[k]) for k in EVENTS]
            for k, column in (
                ("rate8", "by8"),
                ("rate16", "by16"),
                ("alarm_rate", "alerts"),
            ):
                assert math.isclose(
                    float(row[k]),
                    counts[EVENTS.index(column)] / counts[0],
                    rel_tol=1e-9,
                )
        for key, row in table("work.tsv", "panel game law method", 160).items():
            assert self.scores[key][0] == int(row["games"]) == 4096
            assert self.scores[key][len(EVENTS) :] == [int(row[k]) for k in WORK]
        for key, row in table("collection.tsv", "panel game", 6).items():
            assert key in self.work
            assert all(int(row[k]) == v for k, v in self.work[key].items())
        verify_tests(self.changes)


def audit(path):
    salts = registration(path)
    recount = Recount()
    recount.read(path, "tune", salts["tune"])
    recount.tune()
    for p in ("a", "b"):
        recount.read(path, p, salts[p])
    recount.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    audit(parser.parse_args().records)
