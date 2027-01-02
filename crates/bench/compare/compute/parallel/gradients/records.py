"""Authenticate the two paths and expose compact legal menus for offline replay."""

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from collect import GROUPS, HERE, WARM, binding
from gradient import correct

# isort: split
from plans import GAMES, TURNS, Job, K, at, legal
from positions import MODEL, Q, encode, expect, factor, signed
from replay import Ledger, device, histories, state, verify_job

LOW, HIGH = factor(-Q, 1), factor(Q, 1)


@dataclass(frozen=True)
class Menu:
    group: str
    phase: int
    game: int
    moves: tuple[int, ...]
    prior: tuple[int, ...]
    root: int
    scores: tuple[int, ...]
    lists: tuple[tuple[int, ...], ...]

    def sparse(self):
        needs = sorted(set().union(*self.lists))
        return {
            "prior": self.prior,
            "low": LOW,
            "high": HIGH,
            "lists": self.lists,
            "answers": {i: (factor(self.scores[i], 1), self.scores[i]) for i in needs},
        }


def reveal():
    lines = (HERE / "reveal.txt").read_text(encoding="ascii").splitlines()
    keys = dict(zip(GROUPS, map(bytes.fromhex, lines), strict=True))
    expect(len(set(keys.values())) == len(keys), "duplicate seeds")
    for group, key in keys.items():
        binding(group, key)
    return keys


def read(records, group, key):
    folder = records / group
    meta = json.loads((folder / "session.json").read_bytes())
    expect(meta["group"] == group and meta["binding"] == binding(group, key), "panel")
    expect(meta["model"] == MODEL and meta["gpu"], "device")
    expect(len(meta["control"]) == len(WARM), "calibration count")
    for white, policy in meta["control"]:
        state(white, policy)
    ledger = Ledger(meta)
    ledger.read(len(WARM), True)
    ledger.read(32 * len(WARM), True)
    for t in range(TURNS[-1] + 2):
        ledger.read(sum(t <= at(len(TURNS) - 1, g) for g in range(GAMES)), True)
    initial = ledger.count
    with gzip.open(folder / "games.jsonl.gz") as z:
        snapshots = histories(map(json.loads, z), key)
    with gzip.open(folder / "calls.jsonl.gz") as z:
        calls = [json.loads(line) for line in z]
    order = [(h, arm) for h in range(len(TURNS)) for arm in ("tickets", "dense")]
    tickets = {}
    menus = []
    last = 0
    for (h, arm), row in zip(order, calls, strict=True):
        expect((row["phase"], row["arm"]) == (h, arm), "order")
        start, roots, prepare, answer, last_end = row["times"]
        expect(last <= start < roots < prepare < answer < last_end, "clock")
        last = last_end
        ledger.read(GAMES, True, roots - start)
        ledger.read(sum(len(x["ids"]) for x in row["jobs"]), False, answer - prepare)
        for g, pair, job in zip(range(GAMES), row["roots"], row["jobs"], strict=True):
            turn = at(h, g)
            moves, white, p = snapshots[g, turn]
            expect(pair == [white, p], "prior or root drift")
            verify_job(key, arm, g, moves, p, job)
            if arm == "tickets":
                tickets[h, g] = job
                continue
            paid = tickets[h, g]
            dense = dict(zip(job["ids"], job["q"], strict=True))
            expect([dense[i] for i in paid["ids"]] == paid["q"], "paid score drift")
            proposal = Job(key, "tickets", g, moves, p)
            expect(proposal.plan.k == K == 4, "width")
            expect(legal(p) == tuple(job["ids"]), "menu")
            menu = Menu(
                group,
                h,
                g,
                moves,
                proposal.prior,
                signed(white, turn),
                tuple(job["q"]),
                proposal.plan.lists,
            )
            packet = menu.sparse()
            packet["answers"] = {
                i: (m, q / Q) for i, (m, q) in packet["answers"].items()
            }
            result = correct(**packet)
            expect(abs(sum(result.signed) - 1) < 1e-11, "signed mass")
            menus.append(menu)
    expect(next(ledger.waves, None) is None, "trailing request")
    sensors = device(folder / "device.csv")
    stats = meta["stats"]
    sparse = sum(len(job["ids"]) for job in tickets.values())
    full = sum(len(r.prior) for r in menus)
    expect(ledger.count == initial + 2 * len(menus) + sparse + full, "accounting")
    expect(0 < stats["batches"] <= stats["rows"] == 2 * ledger.count, "engine counters")
    summary = dict(
        group=group,
        setup=initial,
        roots=2 * len(menus),
        sparse=sparse,
        dense=full,
        **stats,
        seconds=meta["elapsed_ns"] / 1e9,
        **sensors,
    )
    return menus, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, required=True)
    cli.add_argument("--group", choices=GROUPS, required=True)
    cli.add_argument("--key", type=Path)
    cli.add_argument("--device", type=Path)
    args = cli.parse_args()
    key = args.key.read_bytes() if args.key else reveal()[args.group]
    menus, summary = read(args.records, args.group, key)
    print(summary)
    if args.device:
        with args.device.open("xb") as out:
            for menu in menus:
                out.write(encode(menu.sparse()))
