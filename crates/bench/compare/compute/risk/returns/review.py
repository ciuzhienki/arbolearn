"""Decompose clean waits at reset using frozen policies. No training or simulation."""

import argparse
import hashlib
import lzma
from collections import defaultdict, namedtuple
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "flip" / "records.sha256"
EPS = 1e-8
HORIZON = 64
NAMES = [
    "reward",
    "goal",
    "fall",
    "repeat",
    "visits",
    "stay",
    "idle",
    "initial",
    "after_fall",
    "after_move",
    "pure",
    "mixed",
    "departed",
]
Score = namedtuple("Score", (*NAMES, "action", "trap"))


def check(ok):
    if not ok:
        raise ValueError(
            "inconsistent Flip archive, policy scores, or diagnostic table"
        )


def cliff(policy, p):
    check(len(policy) == 37 and set(policy) <= set("0123") and 0.35 <= p <= 0.74)
    for s, a in enumerate(map(int, policy)):
        for turn, prob in ((0, p), (-1, (1 - p) / 2), (1, (1 - p) / 2)):
            dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[(a + turn) % 4]
            y, x = divmod(s, 12)
            j = max(0, min(y + dy, 3)) * 12 + max(0, min(x + dx, 11))
            yield s, 37 if j == 47 else min(j, 36), prob, 36 < j < 47


def propagate(edges, root, goal):
    clean = sum(q for s, j, q, hit in edges if s == j == root and not hit)
    hold = sum(q for s, j, q, _ in edges if s == j == root)
    mass = [0.0] * (goal + 1)
    mass[root] = 1.0
    dry = mass.copy()
    first, reset, ordinary = 1.0, 0.0, 0.0
    initial = after_fall = after_move = visits = reward = won = any_fall = falls = 0.0
    for _ in range(HORIZON):
        check(abs(first + reset + ordinary - mass[root]) < EPS)
        visits += mass[root]
        initial += clean * first
        after_fall += clean * reset
        after_move += clean * ordinary
        first *= hold
        reset *= hold
        ordinary *= hold
        future = [0.0] * (goal + 1)
        safe = future.copy()
        for s, j, q, hit in edges:
            if not mass[s]:
                continue
            w = mass[s] * q
            future[j] += w
            reward -= w
            if hit:
                reward -= 99 * w
                falls += w
                any_fall += dry[s] * q
            else:
                safe[j] += dry[s] * q
            if s != root and j == root:
                if hit:
                    reset += w
                else:
                    ordinary += w
        won += future[goal]
        mass, dry = future, safe
    pure = HORIZON * clean**HORIZON
    held = HORIZON * clean * hold ** (HORIZON - 1)
    return (
        reward,
        won,
        any_fall,
        falls - any_fall,
        visits,
        first,
        clean * visits,
        initial,
        after_fall,
        after_move,
        pure,
        held - pure,
        initial - held,
    )


def panels(records):
    entries = dict(line.split()[::-1] for line in ARCHIVE.read_text().splitlines())
    check({p.name for p in records.iterdir()} == entries.keys())
    for name, digest in entries.items():
        file = records / name
        check(
            not file.is_symlink()
            and hashlib.sha256(file.read_bytes()).hexdigest() == digest
        )
    samples = defaultdict(list)
    for phase in ("blind1", "blind2"):
        with lzma.open(records / f"{phase}.txt.xz", "rt") as stream:
            for i in range(1024 * 7):
                index, level, _ = next(stream).split()
                check(int(index) == i)
                rows = [next(stream) for _ in range(17)]
                if i % 7 != 1:
                    continue
                scores = {}
                for line in rows:
                    row = line.split()
                    name = row[9]
                    if name not in ("Oa", "Flip"):
                        continue
                    cap = int(row[8])
                    policy = row[17]
                    values = propagate(list(cliff(policy, float(level))), 36, 37)
                    check(
                        all(
                            abs(v - float(z)) < EPS
                            for v, z in zip(values[:6], row[21:], strict=True)
                        )
                    )
                    scores[cap, name] = Score(*values, policy[36], int(row[19]))
                for cap in (4, 2):
                    pair = (scores[cap, "Flip"], scores[cap, "Oa"])
                    samples[phase, cap].append(pair)
                    samples["pooled", cap].append(pair)
            check(next(stream, None) is None)
    return samples


def dominates(x, y):
    return (
        x.reward >= y.reward - EPS
        and x.goal >= y.goal - EPS
        and x.fall <= y.fall + EPS
        and x.repeat <= y.repeat + EPS
        and x.stay <= y.stay + EPS
        and x.trap <= y.trap
    )


def summarize(samples):
    rows = [
        [
            "panel",
            "cap",
            "method",
            "n",
            *NAMES,
            "changed_action",
            "chose_flip",
            "losses",
            "worst",
            "more_falls",
            "lower_goal",
            "less_idle_same_stay",
        ]
    ]
    for key, pairs in sorted(samples.items()):
        for method in ("Oa", "Flip", "Shorter", "Guarded"):
            means = []
            saved = []
            for x, y in pairs:
                choose = method == "Flip" or (
                    y.idle - x.idle > EPS
                    and (
                        method == "Shorter" or (method == "Guarded" and dominates(x, y))
                    )
                )
                selected = x if choose else y
                means.append(selected)
                if choose:
                    saved.append((x, y))
            rows.append(
                [
                    *key,
                    method,
                    len(pairs),
                    *[fmean(getattr(s, k) for s in means) for k in NAMES],
                    sum(x.action != y.action for x, y in saved),
                    len(saved),
                    sum(x.reward < y.reward - EPS for x, y in saved),
                    min([0.0] + [x.reward - y.reward for x, y in saved]),
                    sum(x.fall > y.fall + EPS for x, y in saved),
                    sum(x.goal < y.goal - EPS for x, y in saved),
                    sum(
                        y.idle - x.idle > EPS and abs(x.stay - y.stay) < 1e-12
                        for x, y in saved
                    ),
                ]
            )
    return "".join(
        "\t".join(f"{v:.11g}" if isinstance(v, float) else str(v) for v in line) + "\n"
        for line in rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    args = parser.parse_args()
    check(summarize(panels(args.records)) == (HERE / "summary.tsv").read_text())
    print(
        "Verified all 8,192 frozen policy evaluations and the reset-time decomposition."
    )
