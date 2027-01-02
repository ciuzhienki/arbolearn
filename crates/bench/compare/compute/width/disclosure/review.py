"""Audit all Evidence schedules and reconstruct the compact descriptive checks."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

from disclose import (
    HERE,
    SOURCE,
    TARGETS,
    classify,
    compare,
    ledger,
    priority,
    require,
    tables,
)

PANELS = ("a", "b")
CAPS = (8192, 16384)
TARGET_COUNTS = (64, 128, 256)
POOLS = 8192
UNIT = 8 * 1024


def original(name):
    with (SOURCE / name).open() as f:
        yield from csv.DictReader(f, delimiter="\t")


def verify_archive(folder):
    require({p.name for p in folder.iterdir()} == set(ledger.FILES), "inventory")
    require(all(p.is_file() and not p.is_symlink() for p in folder.iterdir()), "type")
    digest = ledger.hashes(folder, ledger.FILES)
    require(digest == (SOURCE / "records.sha256").read_text(), "record digest")
    for name in ledger.META:
        require((folder / name).read_bytes() == (SOURCE / name).read_bytes(), name)
    inputs = {
        name: signature
        for signature, name in (
            line.split("  ", 1)
            for line in (folder / "source.sha256").read_text().splitlines()
        )
    }
    for file in (
        "evidence/priority.py",
        "evidence/ledger.py",
        "evidence/review.py",
        "slice/stage.py",
        "verify/actions.py",
        "verify/jobs.py",
        "verify/frames.py",
        "measure.py",
    ):
        expected = inputs["bench/compare/compute/width/" + file]
        require(ledger.digest((HERE.parent / file).read_bytes()) == expected, file)
    return json.loads((folder / "seeds.json").read_text())


def fixed(pool, cap, target):
    """Pay to a fixed number of pairs in slot order before either readout acts."""
    moves = pairs = positive = passed = 0
    for i, game in enumerate(pool):
        if game.move == game.base:
            continue
        previous = 0
        for k in range(1, TARGETS.index(target) + 1):
            x = game.checks[k - 1]
            charge = x.steps - previous
            if moves + charge > cap:
                return cap, pairs, positive, passed
            moves += charge
            previous = x.steps
            pairs += TARGETS[k] - TARGETS[k - 1]
        positive |= int(x.net > 0) << i
        passed |= int(classify(x)[0]) << i
    return moves, pairs, positive, passed


def audit(pool, mask, law):
    """Score the mask after scheduling. The first 1,024 pairs give the gain."""
    if not mask:
        return 0, 0, 0
    net = 0
    certain = possible = False
    for slot, game in enumerate(pool):
        if mask >> slot & 1:
            first, last = game.audits[law]
            require(first.n == 1024, "audit denominator")
            net += first.net
            certain |= last.severity == 1
            possible |= last.severity >= 0
    return net, int(certain), int(possible)


def confirm_audits(pool):
    """Independently check the endpoints retained by the frozen trajectory reader."""
    certain = 0
    for i, game in enumerate(pool):
        for law, (first, last) in enumerate(game.audits):
            require(
                first.n == 1024 and last.n in (1024, 4096, 16384, 65536), "audit size"
            )
            for sample in (first, last):
                h = sample.counts
                delta = (2 * (h[2] - h[6]) + h[1] + h[5] - h[3] - h[7]) / sample.n
                radius = sqrt(176 / sample.n)
                severe = int(delta + radius < -0.25) - int(delta - radius > -0.25)
                require(severe == sample.severity, "audit classification")
            require((first == last) == (first.severity != 0), "first audit stop")
            require(last.severity != 0 or last.n == 65536, "early unresolved audit")
            if law == 0 and last.severity == 1:
                certain |= 1 << i
    return certain


def partition(first, second):
    left = [x[:2] for x in first.trace]
    right = [x[:2] for x in second.trace]
    if left == right:
        require(
            first.mask == second.mask and first.partial == second.partial,
            "identical order",
        )
        return "same"
    require(any(a != b for a, b in zip(left, right, strict=False)), "missing split")
    if first.pairs == second.pairs:
        return "equal"
    return "fewer" if first.pairs < second.pairs else "more"


def table(prefix, fields, data):
    rows = []
    for k, r in sorted(data.items()):
        rows.append((*k, *(r[name] for name in fields.split())))
    return priority.render(prefix + " " + fields, rows)


class Review:
    def __init__(self, folder):
        self.scores, self.ranks, self.quotas = tables(folder)
        self.matches = defaultdict(Counter)
        self.groups = defaultdict(Counter)
        self.outcomes = defaultdict(Counter)
        self.differences = defaultdict(Counter)

    def match(self, panel, pool, cap):
        runs = {}
        gains = {}
        for name in priority.ALL:
            quota = self.quotas.get((cap, name), 0)
            x, last = compare(pool, name, cap, quota, self.scores, self.ranks)
            if name == "evidence":
                last_mask = last
            runs[name] = x
            gains[name] = audit(pool, x.mask, 0)[0]
            self.matches[panel, cap, name].update(
                pools=1,
                starts=len(x.trace),
                competing=sum(t[3] for t in x.trace),
                interrupted=int(x.partial > 0),
                partial=x.partial,
                moves=x.moves,
                pairs=x.pairs,
                switches=x.mask.bit_count(),
                low_ns=x.low,
                high_ns=x.high,
                net=gains[name],
            )
        require(len({x.moves for x in runs.values()}) == 1, "different charges")
        e, s = runs["evidence"], runs["stage"]
        diff = gains["evidence"] - gains["stage"]
        group = partition(e, s)
        self.groups[cap, group].update(
            pools=1,
            changed=int(e.mask != s.mask),
            positive=int(diff > 0),
            negative=int(diff < 0),
            e_partial=e.partial,
            s_partial=s.partial,
            e_pairs=e.pairs,
            s_pairs=s.pairs,
            net=diff,
        )
        return e, s, last_mask, gains

    def diagnostic(self, panel, pool, cap, e, s, last_mask):
        paths = {
            "evidence": (e.moves, e.pairs, e.mask),
            "stage": (s.moves, s.pairs, s.mask),
            "last": (e.moves, e.pairs, last_mask),
        }
        for n in TARGET_COUNTS:
            moves, pairs, mean, gate = fixed(pool, cap, n)
            require(gate & ~mean == 0, "fixed without positive mean")
            paths[f"mean{n}"] = moves, pairs, mean
            paths[f"fixed{n}"] = moves, pairs, gate
        gains = {}
        for name, (moves, pairs, mask) in paths.items():
            for law, label in enumerate(ledger.LAWS):
                gain, certain, possible = audit(pool, mask, law)
                self.outcomes[cap, name, label].update(
                    pools=1,
                    moves=moves,
                    pairs=pairs,
                    switches=mask.bit_count(),
                    changed=int(bool(mask)),
                    certain=certain,
                    possible=possible,
                    net=gain,
                )
                if law == 0:
                    gains[name] = gain
        for name in ("stage", "last", *(f"mean{v}" for v in TARGET_COUNTS)):
            controls = ["evidence"]
            if name.startswith("mean"):
                controls.append(name.replace("mean", "fixed"))
            for base in controls:
                diff = gains[name] - gains[base]
                self.differences[cap, name, base].update(
                    {
                        panel: diff,
                        "n": 1,
                        "positive": int(diff > 0),
                        "negative": int(diff < 0),
                        "squares": diff * diff,
                        "equal_moves": int(paths[name][0] == paths[base][0]),
                    }
                )
        return gains

    def check(self):
        for row in original("work.tsv"):
            panel = row["panel"]
            if panel in PANELS:
                key = panel, int(row["cap"]), row["method"]
                r = self.matches[key]
                require(r["starts"] == int(row["looks"]) + r["interrupted"], "starts")
                for field in (
                    "pools",
                    "moves",
                    "pairs",
                    "switches",
                    "interrupted",
                    "partial",
                    "low_ns",
                    "high_ns",
                ):
                    require(int(row[field]) == r[field], f"{key} {field}")
        require(len(self.matches) == 24, "missing method")
        for row in original("paired.tsv"):
            cap, name = int(row["cap"]), row["against"]
            for p in PANELS:
                d = (
                    self.matches[p, cap, "evidence"]["net"]
                    - self.matches[p, cap, name]["net"]
                )
                require(row[p] == format(d / (4096 * UNIT), ".9g"), "panel difference")
            if name == "stage":
                for field in ("positive", "negative"):
                    total = sum(v[field] for k, v in self.groups.items() if k[0] == cap)
                    require(total == int(row[field]), "Stage contrasts")
        for row in original("quality.tsv"):
            if row["method"] in ("evidence", "stage"):
                r = self.outcomes[int(row["cap"]), row["method"], row["law"]]
                require(r["certain"] == int(row["certain_pools"]), "certain cases")
                require(r["possible"] == int(row["possible_pools"]), "possible cases")
                require(row["gain"] == format(r["net"] / (UNIT * POOLS), ".9g"), "gain")

    def report(self):
        self.check()
        for r in self.groups.values():
            r["contribution"] = r["net"] / (UNIT * POOLS)
        for r in self.outcomes.values():
            require(r["pools"] == POOLS, "number of pools")
            r["gain"] = r["net"] / (UNIT * POOLS)
        for r in self.differences.values():
            n = r["n"]
            require(n == POOLS, "incomplete difference")
            total = r["a"] + r["b"]
            for p in PANELS:
                r[p] /= 4096 * UNIT
            r["mean"] = total / (n * UNIT)
            r["se"] = sqrt((r["squares"] - total**2 / n) / (n * (n - 1))) / UNIT
        return {
            "matches.tsv": table(
                "panel cap method",
                "pools starts competing interrupted partial moves pairs switches net",
                self.matches,
            ),
            "stage.tsv": table(
                "cap order",
                "pools changed positive negative e_partial s_partial e_pairs s_pairs contribution",
                self.groups,
            ),
            "outcomes.tsv": table(
                "cap method law",
                "pools moves pairs switches changed certain possible gain",
                self.outcomes,
            ),
            "differences.tsv": table(
                "cap method reference",
                "n equal_moves positive negative a b mean se",
                self.differences,
            ),
        }


def pools(folder, salts, panel):
    """Reuse archived move masks. The Evidence review already rebuilds each board."""
    cost = Counter()
    with gzip.open(folder / f"{panel}.txt.gz", "rt", encoding="ascii") as stream:
        for block in ledger.blocks(panel, salts):
            pool = []
            for job in block:
                row = next(stream).split(maxsplit=7)
                require(row[0] == "G" and int(row[1]) == job[0], "position order")
                legal = int(row[6])
                valid = {i for i in range(64) if legal >> i & 1}
                pool.append(ledger.read(stream, valid, True, cost))
            require(len(pool) == 8, "pool size")
            yield pool
        require(next(stream, None) is None, "extra position")


def rebuild(folder):
    salts = verify_archive(folder)
    review = Review(folder)
    shortest = None
    last_certain = {cap: set() for cap in CAPS}
    for panel in PANELS:
        for j, pool in enumerate(pools(folder, salts, panel)):
            last_masks = {}
            for cap in CAPS:
                try:
                    e, s, last, scores = review.match(panel, pool, cap)
                    last_masks[cap] = last
                    diagnostics = review.diagnostic(panel, pool, cap, e, s, last)
                    for key in ("evidence", "stage"):
                        require(scores[key] == diagnostics[key], "inconsistent scores")
                except (ValueError, AssertionError) as exc:
                    raise ValueError(f"panel {panel}, pool {j}, cap {cap}") from exc
            # Offline observations only after both schedules and diagnostics.
            certain = confirm_audits(pool)
            for cap, mask in last_masks.items():
                if mask & certain:
                    last_certain[cap].add((panel, j))
            for game in pool:
                if game.checks:
                    cost = game.checks[-1].steps
                    shortest = cost if shortest is None else min(shortest, cost)
        print(f"Matched all decisions on panel {panel}", flush=True)
    print(f"The shortest complete 256 pair check took {shortest} moves.")
    overlap = len(last_certain[8192] & last_certain[16384])
    print(f"Uniform pools with certain harm under Last at both limits: {overlap}")
    verify_archive(folder)
    return review.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    args = parser.parse_args()
    for file, expected in rebuild(args.records).items():
        require((HERE / file).read_bytes() == expected.encode(), f"different {file}")
    print("Reproduced all four disclosure tables.")


if __name__ == "__main__":
    main()
