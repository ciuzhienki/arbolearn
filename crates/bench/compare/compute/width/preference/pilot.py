"""Rebuild the four pilot thresholds directly from the evidence records."""

import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
VETO = HERE.parent / "veto"
sys.path.insert(0, str(VETO))

import front
from front import OLD, ROOT, ledger, priority, require


def check(manifest, directory, names):
    expected = {
        row.split()[1]: row.split()[0] for row in manifest.read_text().splitlines()
    }
    for name in names:
        with (directory / name).open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        require(digest == expected[name], f"digest for {name}")


def prior(sample):
    # The pilot kept this unused score for a different control.
    return (
        math.fsum(
            math.exp(
                math.fsum(
                    count * math.log1p(step * ((j % 3 - j // 3) / 2 + 0.125))
                    for j, count in enumerate(sample.counts)
                )
            )
            for step in (0.125, 0.25, 0.5, 1)
        )
        / 4
    )


def extract(records, work):
    names = ("a.txt.gz", "b.txt.gz", "trained.tsv")
    check(OLD / "records.sha256", records, names)
    check(OLD / "records.sha256", OLD, names[2:])
    ranks = front.ranks()
    cost = Counter()
    with (
        (work / "jobs.in").open("w") as jobs,
        (work / "labels.jsonl").open("w") as labels,
    ):
        for panel, name in enumerate(names[:2]):
            with gzip.open(records / name, "rt", encoding="ascii") as src:
                for i in range(4096):
                    pool = panel * 4096 + i
                    boards, games = [], []
                    for _ in range(8):
                        line = next(src).split()
                        require(line[0] == "G", "board")
                        boards.append(line[4:6])
                        moves = {m for m in range(64) if int(line[6]) & (1 << m)}
                        games.append(ledger.read(src, moves, True, cost))
                    observations = [(g.gap, g.checks) for g in games]
                    mask = priority.play(observations, "evidence", 16384, ranks).mask
                    row = []
                    for k, game in enumerate(games):
                        if mask & (1 << k):
                            seed = 97_000_000 + pool * 128
                            print(
                                pool,
                                k,
                                *boards[k],
                                game.base,
                                game.move,
                                seed + 12 * k,
                                seed + 100,
                                file=jobs,
                            )
                            x = game.checks[priority.close(game.checks)]
                            row.append(
                                [
                                    k,
                                    x.n,
                                    x.net / x.n,
                                    prior(x),
                                    [a.first.net / 1024 for a in game.audits],
                                    [a.last.severity for a in game.audits],
                                    [a.last.net / a.last.n for a in game.audits],
                                ]
                            )
                    print(json.dumps(row), file=labels)
                require(next(src, None) is None, "panel length")


def replay(work):
    text = (VETO / "slice.rs").read_text()
    blocks = work / "blocks.rs"
    blocks.write_text(text[text.index("const BORDER:") : text.index("fn audit(")])
    lib = work / "libarbolearn.rlib"
    run = ["rustc", "--edition=2024", "-Ccodegen-units=1"]
    subprocess.run(
        [
            *run,
            "--crate-name=arbolearn",
            "--crate-type=lib",
            "--cfg",
            'feature="search"',
            ROOT / "src/lib.rs",
            "-o",
            lib,
        ],
        check=True,
    )
    probe = work / "probe"
    subprocess.run(
        [
            *run,
            "-O",
            "--extern",
            f"arbolearn={lib}",
            "--cfg",
            "arbolearn_legacy",
            HERE / "pilot.rs",
            "-o",
            probe,
        ],
        env=dict(os.environ, BLOCKS=str(blocks)),
        check=True,
    )
    with (work / "jobs.in").open("rb") as src, (work / "probes.log").open("wb") as out:
        subprocess.run([probe], stdin=src, stdout=out, check=True)


def samples(records):
    with TemporaryDirectory() as temp:
        work = Path(temp).resolve()
        extract(records, work)
        replay(work)
        check(HERE / "pilot.sha256", work, ("jobs.in", "labels.jsonl", "probes.log"))
        with (
            (work / "labels.jsonl").open() as labels,
            (work / "probes.log").open() as probes,
        ):
            for pool, line in enumerate(labels):
                switches = []
                for k, _, _, _, gain, risk, _ in json.loads(line):
                    i, slot, *fields = map(int, next(probes).split())
                    require((i, slot, len(fields)) == (pool, k, 20), "pilot order")
                    cues = tuple(int(fields[j + 1] == 2) for j in (0, 10))
                    blocks = tuple(
                        tuple(
                            zip(
                                fields[j + 2 : j + 10 : 2],
                                fields[j + 3 : j + 10 : 2],
                                strict=True,
                            )
                        )
                        for j in (0, 10)
                    )
                    switches.append(
                        (cues, blocks, tuple(int(x * 1024) for x in gain[:2]), risk[:2])
                    )
                yield switches
            require(next(probes, None) is None, "extra probe")
