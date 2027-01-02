"""Short CPU comparisons against OpenSpiel's C++ bots and exact oracles.

usage: sampled_bench.py [--seeds N]
Build with cargo build --release --manifest-path crates/bench/compare/Cargo.toml --example sampled
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import common
import pyspiel

BINARY = Path(__file__).resolve().parents[1] / "target/release/examples/sampled"


def rust(*args):
    output = subprocess.check_output([BINARY, *map(str, args)], text=True)
    return [json.loads(line) for line in output.splitlines()]


def roots(game):
    """One representative per information state, after the private deal."""
    result = {}

    def visit(state):
        if state.is_terminal():
            return
        if not state.is_chance_node():
            result.setdefault(state.information_state_string(), state)
        for action in state.legal_actions():
            visit(state.child(action))

    visit(game.new_initial_state())
    return result


def kuhn(game, states, budget, seed, library):
    if library == "sampled":
        rows = rust("kuhn", budget, seed)
        policy = {r["key"]: r["policy"] for r in rows}
        seconds = sum(r["seconds"] for r in rows)
    else:
        policy = {}
        seconds = 0
        for key, state in states.items():
            evaluator = pyspiel.RandomRolloutEvaluator(1, seed)
            # The first simulation of `ISMCTSBot` evaluates the root without a move.
            bot = pyspiel.ISMCTSBot(seed, evaluator, 2.0, budget + 1)
            start = time.perf_counter()
            policy[key] = bot.get_policy(state)
            seconds += time.perf_counter() - start

    assert policy.keys() == states.keys() and len(policy) == 12
    for key, moves in policy.items():
        assert sorted(a for a, _ in moves) == states[key].legal_actions()
        assert all(0 <= p <= 1 for _, p in moves)
        assert math.isclose(sum(p for _, p in moves), 1.0)
    return {
        "ms_per_table": seconds * 1000,
        "exploitability": pyspiel.exploitability(game, policy),
    }


def matrix(name, budget, seed):
    game = pyspiel.load_game(name)
    payoffs = game.row_utilities()
    assert (game.col_utilities() == -payoffs).all()
    scale = abs(payoffs).max()
    data = json.dumps((payoffs / scale).tolist())
    rows = rust("matrix", budget, seed, data)
    # Both observers see the same board and use the same seed. They read different coordinates of the same sequence of joint moves.
    p, q = [r["policy"] for r in rows]
    assert all(math.isclose(sum(policy), 1.0) for policy in (p, q))
    return {
        "normalized_gap": float(((payoffs @ q).max() - (p @ payoffs).min()) / scale),
        "uniform_gap": float((payoffs.mean(1).max() - payoffs.mean(0).min()) / scale),
    }


def open_spiel_nim(size, budget, seed):
    game = pyspiel.load_game("nim", {"pile_sizes": str(size), "is_misere": False})
    state = game.new_initial_state()
    evaluator = pyspiel.RandomRolloutEvaluator(1, seed)
    bot = pyspiel.MCTSBot(game, evaluator, 2.0, budget + 1, 1024, False, seed, False)
    before = common.peak_memory()
    start = time.perf_counter()
    action = bot.step(state)
    elapsed = time.perf_counter() - start
    assert 0 <= action < size
    return {
        "seconds": elapsed,
        "rss": common.peak_memory() - before,
        "optimal": action + 1 == size,
    }


def nim(size, budget, seed, library):
    if library == "open_spiel":
        cmd = [sys.executable, __file__, "--nim", str(size), str(budget), str(seed)]
        row = json.loads(subprocess.check_output(cmd, text=True))
    else:
        (row,) = rust("nim", budget, seed, library, size)
    result = {
        "ms": row["seconds"] * 1000,
        "rss_kib": row["rss"] / 1024,
        "optimal": int(row["optimal"]),
    }
    if "nodes" in row:
        result.update(nodes=row["nodes"], generated=row["generated"])
    if row.get("edges") is not None:
        result.update(edges=row["edges"])
    return result


def report(game, library, budget, records):
    data = {key: median(r[key] for r in records) for key in records[0]}
    if "optimal" in data:
        data["optimal"] = sum(r["optimal"] for r in records)
    print(
        json.dumps(
            dict(game=game, library=library, budget=budget, seeds=len(records), **data)
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--nim", type=int, nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.nim:
        print(json.dumps(open_spiel_nim(*args.nim)))
        return
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    seeds = range(1, args.seeds + 1)
    game = pyspiel.load_game("kuhn_poker")
    states = roots(game)
    for budget in [128, 1024]:
        for lib in ["sampled", "open_spiel"]:
            report(
                "kuhn", lib, budget, [kuhn(game, states, budget, s, lib) for s in seeds]
            )
    for name in ["matrix_rps", "matrix_brps"]:
        report(name, "sampled", 4096, [matrix(name, 4096, s) for s in seeds])
    for size in [64, 4096, 65536]:
        for lib in ["sampled", "widen", "graph", "mctrust", "open_spiel"]:
            report(f"nim-{size}", lib, 64, [nim(size, 64, s, lib) for s in seeds])


if __name__ == "__main__":
    main()
