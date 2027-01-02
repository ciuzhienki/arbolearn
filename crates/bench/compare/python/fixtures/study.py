"""Build a paired study in a temporary directory without measurements or binaries."""

import json
from itertools import product

import public_copy
import report
import trials


def host(architecture):
    config = {"workers": 1, "games": 2, "budget": 8}
    blocks = []
    for index, order in enumerate(trials.schedule()):
        seed = trials.SEED + 10000 * index
        runs = [
            dict(
                library=name.split("+")[0],
                reuse="+" in name,
                **config,
                seed=seed,
                seconds=1,
                games_per_second=2,
                decisions_per_second=100,
                decisions=100,
                forced=0,
                draws=0,
                p50_ms=1,
                p95_ms=2,
            )
            for name in order
        ]
        counts = dict.fromkeys(trials.EVENTS, index)
        blocks.append({"seed": seed, "runs": runs, "before": counts, "after": counts})
    return dict(
        architecture=architecture,
        kernel="6.1.2-private",
        cpus=[0],
        python="test",
        binary=architecture,
        wide_binary="wide",
        **config,
        blocks=blocks,
        wide=[
            [engine, width, visits, 1, 1]
            for engine, width, visits in product(
                report.WIDE, report.WIDTHS, report.VISITS
            )
        ],
    )


def positions():
    # A legal three-empty endgame and its half-turn. Two moves win and one loses.
    moves = (
        [37, 43, 42, 29, 44, 34, 22, 46, 25, 45, 53, 51, 21, 16, 47, 38, 30, 39, 60]
        + [13, 4, 58, 52, 50, 31, 55, 19, 20, 54, 61, 11, 5, 62, 23, 41, 10, 6, 18]
        + [9, 17, 15, 49, 26, 1, 0, 8, 56, 40, 14, 33, 57, 12, 32, 63, 3, 2, 59]
    )
    for index in range(2):
        a, b, c = (7, 24, 48) if index == 0 else (15, 39, 56)
        choices = {name: [a, b, c] for name in trials.FRESH}
        choices["open_spiel"] = [b, a, c]
        yield {
            "seed": trials.SEED + index,
            "position": {"moves": moves, "values": [[a, 1], [b, -1], [c, 1]]},
            "choices": choices,
        }
        moves = [63 - square for square in moves]


def policies():
    for game, players, budgets in (
        ("kuhn", ("sampled", "open_spiel"), (128, 1024)),
        ("matrix_rps", ("sampled",), (256, 4096, 16384)),
        ("matrix_brps", ("sampled",), (256, 4096, 16384)),
        ("goofspiel", ("sampled",), (256, 4096)),
    ):
        for player, budget in product(players, budgets):
            scores = [0, 1] * (16 if game == "goofspiel" else 64)
            yield {"game": game, "player": player, "budget": budget, "scores": scores}


def publish(directory):
    def write(name, **fields):
        (directory / name).write_text(json.dumps(fields))

    write("arm64.json", started=0, finished=1, **host("aarch64"))
    write("x86-64.json", started=0, finished=1, **host("x86_64"))
    peer = {
        "schema": 1,
        "architecture": "x86_64",
        "python": "test",
        "open_spiel": "test",
        "numpy": "test",
        "started": 0,
        "finished": 1,
    }
    panel = dict(
        **peer,
        binary="x86_64",
        workers=1,
        seed=trials.SEED,
        budgets=[64, 256, 1024],
        empties=3,
        rows=list(positions()),
    )
    write("strength.json", **panel)
    write(
        "audit.json",
        schema=1,
        open_spiel="test",
        stride=25,
        values=[[[7, 1], [24, -1], [48, 1]]],
    )
    write(
        "policies.json",
        **peer,
        binary="sampled",
        first_seed=1,
        tests=list(policies()),
        goof_uniform=1,
        kuhn_cfr_plus=0,
        nim=list(product(report.WIDTHS, report.VISITS)),
    )
    write(
        "build.json",
        base="test",
        dirty=False,
        rustc="test",
        source_sha256="source",
        arm_panel_sha256=report.replica_hash(panel),
        lock_sha256="lock",
        packages=[],
        raw={name: trials.sha(directory / name) for name in report.RAW},
    )
    write("l4.json", runs=[])
    write("benchmarks.json", runs=[{"machine": "CPU, Linux 6.1.2-private"}])
    output = directory / "public"
    public_copy.publish(directory, output)
    return output
