"""Recover actions analytically for two equal-depth unary search branches."""

import csv
import gzip
import math
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from floor import review as prior
from oracle import Stream, standardized
from plan import DRAWS, require

METHODS = (0, 32, 36, 38)
ORDERS = ((0, 32, 38, 36), (32, 36, 0, 38), (36, 38, 32, 0), (38, 0, 36, 32))


def branches(root, estimate, hits):
    require(len(hits) == 32 and all(0 <= h <= 16 for h in hits), "fitted payments")
    require(abs(estimate - max(root.q)) < 1e-10, "critic root")
    z = standardized([(x + y) / 2 for x, y in zip(root.q, root.r, strict=True)])
    selected = []
    for i in root.mean[:2]:
        weight = struct.unpack(
            "f", struct.pack("f", math.exp(z[i]) / math.exp(max(z)))
        )[0]
        q, reward = root.q[i], hits[i] / 16
        selected.append(
            (i, math.log(weight), q, reward, (q - estimate) ** 2, (reward - q / 9) ** 2)
        )
    return selected


def choice(selected, visits):
    # Each visit adds one step. Average the geometric bootstrap over all reached depths.
    depth = visits // 2
    carry = (1 - 0.9**depth) / (0.1 * depth)
    squared = math.fsum(first + (depth - 1) * later for *_, first, later in selected)
    scale = math.sqrt(depth) / max(1e-8, math.sqrt(squared / (2 * visits)))

    def score(row):
        _, logit, q, reward, _, _ = row
        return logit + scale * (carry * q + (1 - carry) * 9 * reward)

    return max(selected, key=score)[0]


def read(path, jobs, signature):
    weights = prior.parse((prior.PRIOR / "coefficients.tsv").read_text())[
        "contracts", 32
    ]
    with gzip.open(path, "rt", encoding="ascii") as stream:
        lines = csv.reader(stream, delimiter="\t")
        for panel, index, seed in jobs:
            tag, p, i, s, fit, draws = next(lines)
            require(
                (tag, p, int(i), int(s)) == ("P", panel, index, seed), "pool identity"
            )
            require(int(fit) > 0 and int(draws) == DRAWS["contracts"], "fit cost")
            inputs, scores, menus = [], [], []
            rng = Stream(seed)
            for data in prior.roots("contracts", seed):
                *row, estimate, counts = next(lines)
                gains, root, _ = prior.verify_root(row, data, weights)
                hits = tuple(map(int, counts.split(",")))
                require(len(hits) == 32, "payment count")
                rates = [rng.uniform() for _ in range(32)]
                sampler = Stream(rng.next())
                require(rng.next() == data[1], "search seed")
                for forecast in (None, root.q, root.r):
                    for j, payment in enumerate(rates):
                        count = sum(sampler.uniform() < payment for _ in range(16))
                        if forecast is None:
                            require(count == hits[j], "transition samples")
                        else:
                            require(
                                abs(forecast[j] - 9 * count / 16) < 1e-10,
                                "critic samples",
                            )
                inputs.append(root)
                scores.append(gains)
                menus.append(branches(root, float(estimate), hits))
            allocation = prior.protect(scores)
            batches = {}
            for fixed in ORDERS[index % 4]:
                tag, label, ns, *rows = next(lines)
                require(
                    (tag, int(label)) == ("D", fixed) and int(ns) > 0, "timing order"
                )
                actions, losses = [], []
                for text, units, root, menu in zip(
                    rows, allocation, inputs, menus, strict=True
                ):
                    action, n, initial, recurrent = map(int, text.split(","))
                    require(
                        initial == 1 and recurrent == n == (fixed or 16 * units), "cost"
                    )
                    require(action == choice(menu, n), "analytical action mismatch")
                    actions.append(action)
                    losses.append(root.best - root.truth[action])
                signature.update(
                    ("\t".join((panel, i, s, label, *rows)) + "\n").encode()
                )
                batches[fixed] = tuple(actions), tuple(losses), int(ns) / 1000
            yield panel, index, int(fit) / 1000, batches
        require(next(lines, None) is None, "extra pools")
