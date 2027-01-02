# usage: review.py --records DIR [--fresh] [--output DIRECTORY]
"""Audit the complete paired streams from one or both processors."""

import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import audit as a
import estimates
import study
from measure import render
from plan import require


def filepath(host, panel):
    return f"{host}-{panel}.tsv.gz"


def hosts(folder, fresh):
    require(folder.is_dir(), "missing record directory")
    names = {p.name for p in folder.iterdir()}
    active = [h for h in a.HOSTS if not fresh or filepath(h, a.PANELS[0]) in names]
    required = {filepath(h, p) for h in active for p in a.PANELS}
    require(active and required == names, "missing or extra recordings")
    if not fresh:
        study.verify_manifest(a.HERE / "records.sha256", folder, names)
    return active


def decision(fields, times, cell, method, pool):
    require(
        fields == ["D", str(cell), str(method), *pool.records[method]],
        "wrong actions, masks, payments, rows, or order",
    )
    for numbers in times.values():
        require(
            len(numbers) == 10
            and min(numbers) >= 0
            and numbers[2] == sum(numbers[3:])
            and numbers[2] > 0,
            "invalid clock",
        )
        if cell % 2 == 0:
            require(numbers[0] > 0, "missing cold setup")
        else:
            require(not any(numbers[:2]), "repeated warm setup")


@contextmanager
def records(path):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        yield csv.reader(stream, delimiter="\t")


def logs(folder, panel, active, signature, stack):
    files = {
        h: stack.enter_context(records(folder / filepath(h, panel))) for h in active
    }

    def take(tag, start, end):
        observed = {}
        result = None
        for h, stream in files.items():
            row = next(stream, None)
            require(
                row and row[0] == tag and len(row) >= end,
                f"missing or truncated {panel}/{h}/{tag}",
            )
            keep = row[:start] + row[end:]
            require(
                result is None or result == keep,
                f"cross-processor mismatch in {panel}/{tag}",
            )
            result = keep
            if tag == "T":
                require(row[start:end] == [a.HOSTS[h]], "wrong architecture")
            else:
                observed[h] = list(map(int, row[start:end]))
        signature.update(("\t".join(result) + "\n").encode())
        return result, observed

    return files, take


def panel_data(folder, panel, salt, active, signature, groups, count):
    with ExitStack() as stack:
        files, take = logs(folder, panel, active, signature, stack)
        header, _ = take("T", 2, 3)
        require(header == ["T", panel], "wrong panel")
        for i in range(8):
            fields, times = take("W", 2, 3)
            prior = a.LAWS[i // 2 % 2]
            entries = [
                str(q) for n in (4, 16) for row in a.risks(n, prior) for q in row
            ]
            require(fields == ["W", str(i), *entries], "risk table")
            for h, (built,) in times.items():
                require(built > 0, "missing warm setup")
                groups.warm[h, panel, i] = [built]
        for i in range(count):
            fields, times = take("P", 4, 6)
            keys = [a.seed(salt, i, law) for law in a.LAWS]
            require(fields == ["P", str(i), *map(str, keys)], "wrong pool seed")
            for h, draw in times.items():
                require(min(draw) > 0, "missing generation cost")
                groups.draw[h, panel] += sum(draw)
            pools = []
            for law, key in zip(a.LAWS, keys, strict=True):
                rng = a.Stream(key, law)
                hidden = a.Stream(a.drift(key), law)
                raw = [a.v.raw(take("R", 0, 0)[0], rng, hidden) for _ in range(8)]
                sizes = [r[0].n for r in raw]
                groups.forecasts[panel, law] += sum(sizes) * 64
                groups.single[panel, law] += len(set(sizes)) == 1
                for prior in a.LAWS:
                    pool = a.expected(panel, i, prior, raw)
                    for label in pool.labels:
                        groups.quality[panel, law, prior, label].append(
                            estimates.outcome(pool, label)
                        )
                    pools.append(pool)
            for cell, method in a.order(i):
                fields, times = take("D", 5, 15)
                pool = pools[cell // 2]
                decision(fields, times, cell, method, pool)
                rows = 32 if not method else 2 * sum(pool.short) - 32
                for h, numbers in times.items():
                    groups.clocks[h, panel, cell, method].append((*numbers, rows))
        end, release = take("Z", 1, 9)
        require(end == ["Z"], "wrong footer")
        for h, costs in release.items():
            require(min(costs) >= 0, "invalid table release cost")
            for i, t in enumerate(costs):
                groups.warm[h, panel, i].append(t)
        for h, stream in files.items():
            require(next(stream, None) is None, f"trailing data {panel}/{h}")


class Groups:
    def __init__(self):
        self.draw = defaultdict(int)
        self.forecasts = defaultdict(int)
        self.single = defaultdict(int)
        self.quality = defaultdict(list)
        self.clocks = defaultdict(list)
        self.warm = {}


def audit(folder, active, salts, count=a.N):
    signature = hashlib.sha256()
    groups = Groups()
    result = {
        "proof.tsv": render(
            "prior N risk_entries tuples excluded", list(a.exhaustive())
        )
    }
    for panel in a.PANELS:
        panel_data(folder, panel, salts[panel], active, signature, groups, count)
    result.update(estimates.tables(groups, active, count))
    result["decisions.sha256"] = signature.hexdigest() + "\n"
    return result


def compare(result, target, fresh):
    names = {p.name for p in target.glob("*.tsv")} | {"decisions.sha256"}
    require(names == set(result), "unexpected or missing results")
    for name, text in result.items():
        if not fresh or name in (
            "decisions.sha256",
            "proof.tsv",
            "quality.tsv",
            "tests.tsv",
        ):
            require((target / name).read_bytes() == text.encode(), "different " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--salts", type=Path, default=a.HERE / "seeds.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    study.verify_manifest(a.HERE / "source.sha256", a.ROOT)
    require((a.HERE / "records.sha256").is_file(), "registered study incomplete")
    active = hosts(args.records, args.fresh)
    result = audit(args.records, active, a.salts(args.salts))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, text in result.items():
            (args.output / name).write_bytes(text.encode())
    if not args.output or args.fresh:
        compare(result, a.HERE, args.fresh)
    print("Verified", len(active), "architectures,", len(a.PANELS) * 2 * a.N, "pools")
    print("Decision digest", result["decisions.sha256"].strip())
