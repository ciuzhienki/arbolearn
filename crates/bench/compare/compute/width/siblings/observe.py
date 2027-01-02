"""Audit the worker, all independent labels, and the exact first estimates."""

import gzip
from dataclasses import dataclass, replace

import evidence
from panel import (
    CASES,
    SHORT,
    TASKS,
    Play,
    decode,
    peak,
    profile,
    require,
    sha,
    study,
)


@dataclass(slots=True)
class Sample:
    unit: object
    labels: dict
    plays: dict
    traces: dict
    cuts: dict
    clocks: tuple

    def score(self, cell, method):
        return self.labels[self.plays[*cell, method].action]

    def loss(self, cell, method):
        return max(self.labels.values()) - self.score(cell, method)


def observed(text):
    first, *rest = text.split(",")
    eight, four = map(int, first.split(":"))
    values = {}
    for item in rest:
        a, x, k = map(int, item.split(":"))
        require(a not in values and k > 0, "duplicate or empty child trace")
        values[a] = (x, k)
    return (eight, four), values


def validate(sample, direct, seen):
    u = sample.unit
    labels, plays = sample.labels, sample.plays
    task = u.task
    legal = sum(1 << a for a in labels)
    for cell in CASES:
        x = plays[*cell, "A16"]
        require(
            replace(x, ns=plays[*cell, "T16"].ns) == plays[*cell, "T16"],
            "A/A disagreement",
        )
        require(sample.cuts[*cell, "A16"] == sample.cuts[*cell, "T16"], "A/A cuts")
    if task == "J":
        _, costs = decode.schedule.wspt(u.seed, u.play)
        forced = max(costs, key=costs.get)
        require(all(costs[a] <= labels[a] for a in labels), "infeasible forced score")
    for key, x in plays.items():
        p, v, b, m = key
        require(x.ns > 0 and x.action in labels, "clock or legality")
        masks = sample.cuts[key]
        mode = profile(m)
        expected = sample.traces[mode, v] if mode else {}
        require(seen[key] == expected, "first-child replay")
        require(x.moves >= sum(n for _, n in expected.values()), "simulated steps")
        if m in ("Z", "F"):
            work = p * len(labels) if task in "DG" else 0
            action = direct[p] if m == "Z" else forced
            require(
                x
                == Play(
                    action, 0, 1, 144 if m == "F" else work, 0, 0, 0, "direct", x.ns
                ),
                "direct work",
            )
            require(masks == (0, 0), "direct stages")
            continue
        width = 4 if m.endswith("4") else 16
        balanced = m.lstrip("c").startswith("B")
        if width == 4:
            require(x.admitted == plays[p, v, b, "T4"].admitted, "narrow admission")
        else:
            require(x.admitted == legal, "wide admission")
        limit = m in SHORT
        require(not limit or x.rows <= 65, "row cap")
        require(
            x.hit == (x.visits if limit and x.rows == 65 else 0), "limit accounting"
        )
        if x.stop == "rows":
            require(limit and x.rows == 65 and x.visits < b, "row stop")
        elif x.stop == "proof":
            require(
                task in "GD" and labels[x.action] == max(labels.values()),
                "incorrect proof",
            )
        else:
            require(x.stop == "budget" and x.visits == b, "visits")
        result = decode.Result(
            x.action, x.visits, x.rows, x.moves, x.admitted, x.tried, x.peak, x.ns
        )
        result.validate(task, labels, (p, v, b, f"T{width}"))
        if mode:
            require(x.tried == legal and x.rows >= len(labels) + 1, "first visits")
        if task == "J" or (task == "D" and b == 32 and width == 16):
            require(x.tried == x.admitted and x.tried >> x.action & 1, "coverage")
            k = min(len(labels), width)
            if balanced:
                require(x.peak == (x.visits + k - 1) // k, "balance")
            elif x.stop == "budget":
                require(x.peak == peak(k, b), "halving")
        a, d = masks
        if task != "D":
            require(masks == (0, 0), "foreign cut")
            continue
        require(d & ~a == 0 and a & ~x.tried == 0, "cut subsets")
        if b != 32 or width != 16:
            continue
        if balanced:
            require(a == legal and d == 0, "full balance")
            # Each first child has only one outgoing visit.
            other = plays[p, v, b, "B" + mode + "M16"]
            require(replace(x, ns=other.ns) == other, "balanced backups")
        else:
            require(
                a.bit_count() == 8 and d.bit_count() == 4 and (d >> x.action) & 1,
                "short cuts",
            )
            if mode:
                q = evidence.estimate(u, sample.traces, mode, v)
                edges, prior, root = evidence.opening(u, 4 if v else 1)
                scale = evidence.scale(q, root)
                require(
                    evidence.first_cut(edges, prior, p, q, scale) == a,
                    "first-cut disagreement",
                )
                require(
                    sample.cuts[p, v, b, mode + "M16"] == masks,
                    "different common prefix",
                )


def parse(batch, raw, occupied):
    require(raw.endswith(b"\n") and b"\r" not in raw, "partial output")
    lines = iter(raw.decode("ascii").splitlines())
    stable = []

    def get(tag, length):
        x = next(lines, "").split("\t")
        require(len(x) == length and x[0] == tag, "row order")
        require(0 < int(x[-1]) < 10**12, "bad clock")
        if tag == "E":
            require(0 < int(x[2]) < 10**12, "bad solver clock")
        stable.append("\t".join(x[:2] + x[3:-1] if tag == "E" else x[:-1]))
        return x[1:]

    results = []
    for u in batch:
        t, i, seed, play, setup = get("B", 6)
        require(
            (t, int(i), int(seed), int(play)) == (u.task, u.index, u.seed, u.play),
            "unexpected unit",
        )
        plays, cuts, logs = {}, {}, {}
        for key in u.jobs():
            x = get("P", 16)
            require(
                tuple(x[:4]) == tuple(map(str, key)) and key not in plays,
                "unexpected job",
            )
            plays[key] = Play(*map(int, x[4:11]), x[11], int(x[14]), int(x[12]))
            cuts[key], logs[key] = observed(x[13])
        count, solve, desc, note = get("E", 5)
        labels, direct = study.labels_and_prior(u, desc, occupied)
        require(len(labels) == int(count), "label count")
        traces = evidence.traces(u, desc, labels)
        sample = Sample(
            u, labels, plays, traces, cuts, tuple(map(int, (setup, solve, note)))
        )
        validate(sample, direct, logs)
        results.append(sample)
    require(next(lines, None) is None, "trailing row")
    return results, sha(("\n".join(stable) + "\n").encode("ascii"))


def groups(batch, folder, stage, occupied, hashes):
    name = stage + ".tsv.gz"
    samples, hashes[name] = parse(
        batch, gzip.decompress((folder / name).read_bytes()), occupied
    )
    return {task: [s for s in samples if s.unit.task == task] for task in TASKS}
