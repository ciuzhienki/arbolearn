"""Independent minimax audit with OpenSpiel's game and terminal returns.

Uses only move histories for search. Look up the recorded labels after solving.
"""

import argparse
import json
import multiprocessing
from importlib.metadata import version
from pathlib import Path

import openspiel_bench


def solve(state, player, lo=-1, hi=1):
    if state.is_terminal():
        return int(state.returns()[player])
    maximizing = state.current_player() == player
    value = -1 if maximizing else 1
    for move in state.legal_actions():
        v = solve(state.child(move), player, lo, hi)
        if maximizing:
            value = max(value, v)
            lo = max(lo, value)
        else:
            value = min(value, v)
            hi = min(hi, value)
        if lo >= hi:
            break
    return value


def grade(moves):
    state = openspiel_bench.state_of(moves)
    player = state.current_player()
    return [[a, solve(state.child(a), player)] for a in state.legal_actions()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stride", type=int, default=25)
    args = parser.parse_args()
    if args.stride < 1 or args.workers < 1:
        parser.error("need positive stride and workers")
    panel = json.loads(args.panel.read_text())
    indices = range(0, len(panel["rows"]), args.stride)
    tests = [panel["rows"][i]["position"] for i in indices]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        values = pool.map(grade, [p["moves"] for p in tests], chunksize=1)
    for i, p, answers in zip(indices, tests, values, strict=True):
        if sorted(p["values"]) != sorted(answers):
            raise ValueError(f"independent labels disagree on position {i}")
    print(
        json.dumps(
            {
                "schema": 1,
                "open_spiel": version("open_spiel"),
                "stride": args.stride,
                "values": values,
            },
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
