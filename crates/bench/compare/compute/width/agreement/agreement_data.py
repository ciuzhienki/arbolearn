"""Replay job identities, legal actions, work and exact labels for every shard."""

import gzip
from dataclasses import dataclass
from hashlib import sha256

import panels
from jobs import SHARDS, Job, require, units


@dataclass(frozen=True, slots=True)
class Decision:
    job: Job
    action: int
    visits: int
    rows: int
    moves: int
    admitted: int
    tried: int
    peak: int
    ns: int

    def check(self, legal, market):
        j = self.job
        mask = sum(1 << a for a in legal)
        require(self.action in legal and self.ns > 0, "action or clock")
        if j.method == "Z":
            steps = 0 if market else j.prior * len(legal)
            require(
                (
                    self.visits,
                    self.rows,
                    self.moves,
                    self.admitted,
                    self.tried,
                    self.peak,
                )
                == (0, 1, steps, 0, 0, 0),
                "prior charge",
            )
            return
        width = int(j.method.split(".")[1][1:])
        size = self.tried.bit_count()
        require(
            self.admitted.bit_count() == min(len(legal), width)
            and not self.admitted & ~mask,
            "candidate set",
        )
        require(
            self.tried > 0
            and not self.tried & ~self.admitted
            and self.tried >> self.action & 1,
            "played support",
        )
        require(
            0 < self.visits <= j.budget and 1 <= self.rows <= 1 + self.visits,
            "visit budget",
        )
        require(self.peak + size - 1 <= self.visits <= size * self.peak, "peak support")
        if market:
            require(self.moves == 0 and self.visits == j.budget, "market work")
        else:
            copies = 4 if j.rich else 1
            # Every continuation starts at a live position with at most 12 moves
            # remaining. Count at most one pass between moves and two at the end.
            require(
                1 <= self.moves <= self.rows * (12 * j.prior + 26 * copies),
                "rollout work",
            )


@dataclass(slots=True)
class Sample:
    family: str
    index: int
    seed: int
    build_ns: int
    actions: int
    solve_ns: int
    format_ns: int
    key: str
    menu: list
    plays: dict

    def value(self, case, method):
        slot = case[0]
        row = self.plays[case, method]
        return self.menu[slot][row.action]


def parse(batch, data):
    """Only integer clocks may change on deterministic reproduction."""
    require(data.endswith(b"\n") and b"\r" not in data, "line ending")
    records = iter(data.decode("ascii").splitlines())
    signature = sha256()

    def entry(tag, fields=1):
        line = next(records, "")
        parts = line.split("\t")
        require(len(parts) == fields + 2 and parts[0] == tag, "scheduled record " + tag)
        require(parts[-1].isdecimal() and 0 < int(parts[-1]) < 10**12, "clock")
        signature.update((line.rsplit("\t", 1)[0] + "\n").encode())
        return parts[1:-1], int(parts[-1])

    result = []
    for u in batch:
        meta, setup = entry("B", 3)
        require(meta == [u.family, str(u.index), str(u.seed)], "unit identity")
        market = u.family == "S"
        plays = {}
        for job in u.jobs():
            row, ns = entry("P", 13)
            require(row[:6] == list(map(str, job.fields())), "job key or order")
            require(
                all(x.isdecimal() and str(int(x)) == x for x in row[6:]),
                "decision fields",
            )
            p = Decision(job, *map(int, row[6:]), ns)
            case = (job.slot, job.prior, job.rich, job.budget)
            plays[case, job.method] = p
        [count], cost = entry("E")
        labels = []
        formatting = 0
        key = None
        for slot in u.slots:
            (index, description), elapsed = entry("L", 2)
            require(index == str(slot), "start order")
            q = panels.verify(market, u.seed, slot, description)
            divisor = 1 if market else 2
            labels.append({a: v / divisor for a, v in q.items()})
            formatting += elapsed
            fields = description.split("|")
            location = fields[3] if market else "/".join(fields[3:5])
            require(key is None or key == location, "mixed worlds")
            key = location
        require(count == str(120 if market else len(labels[0])), "solver work")
        initial = {}
        priors = {}
        for p in plays.values():
            j = p.job
            p.check(labels[j.slot], market)
            if j.method == "Z":
                require(
                    priors.setdefault((j.slot, j.prior), p.action) == p.action,
                    "prior mismatch",
                )
            else:
                root = j.method.split(".")[1]
                group = (j.slot, j.prior, j.rich, j.budget, root)
                require(
                    initial.setdefault(group, p.admitted) == p.admitted,
                    "admission drift",
                )
        result.append(
            Sample(
                u.family,
                u.index,
                u.seed,
                setup,
                int(count),
                cost,
                formatting,
                key,
                labels,
                plays,
            )
        )
    require(next(records, None) is None, "extra records")
    return result, signature.hexdigest()


def read_panel(directory, panel, salt, families, seen):
    samples = {f: [] for f in families}
    hashes = {}
    try:
        for i in range(SHARDS):
            file = directory / f"{panel}-{i}.tsv.gz"
            require(
                file.is_file() and not file.is_symlink(),
                "missing or linked " + file.name,
            )
            group, hashes[file.name] = parse(
                units(salt, families, i), gzip.decompress(file.read_bytes())
            )
            for sample in group:
                f = sample.family
                origin = sample.key if f == "G" else sample.seed
                require((f, origin) not in seen, "duplicate board or market stream")
                seen.add((f, origin))
                samples[f].append(sample)
    finally:
        panels.close()
    for group in samples.values():
        group.sort(key=lambda x: x.index)
    return samples, hashes
