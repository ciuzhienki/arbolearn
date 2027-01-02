"""Independent checks of policy quality and root expansion cost.

usage: validate_sampled.py [--seeds N]
Requires OpenSpiel and the release build of the sampled example.
"""

import argparse
import json
import math
from statistics import mean, stdev

import numpy as np
import pyspiel
import sampled_bench as bench


def estimate(samples):
    # Uncertainty across random seeds on a fixed game.
    return (
        f"{mean(samples):.5f} ± {1.96 * stdev(samples) / math.sqrt(len(samples)):.5f}"
    )


def poker(seeds):
    game = pyspiel.load_game("kuhn_poker")
    states = bench.roots(game)
    uniform = {key: [(0, 0.5), (1, 0.5)] for key in states}
    print("Kuhn uniform", pyspiel.exploitability(game, uniform))
    solver = pyspiel.CFRPlusSolver(game)
    for _ in range(1024):
        solver.evaluate_and_update_policy()
    print("Kuhn CFR+ 1024", pyspiel.exploitability(game, solver.average_policy()))
    previous = {}
    for budget in (128, 1024):
        samples = {}
        for lib in ("sampled", "open_spiel"):
            values = [
                bench.kuhn(game, states, budget, seed, lib)["exploitability"]
                for seed in seeds
            ]
            print("Kuhn", lib, budget, estimate(values))
            if lib in previous:
                delta = [x - y for x, y in zip(values, previous[lib], strict=True)]
                print("change", lib, estimate(delta))
            samples[lib] = previous[lib] = values
        diff = [
            x - y
            for x, y in zip(samples["sampled"], samples["open_spiel"], strict=True)
        ]
        print("sampled minus OpenSpiel", budget, estimate(diff))


def joint(seeds):
    for game in ("matrix_rps", "matrix_brps"):
        for budget in (256, 4096, 16384):
            rows = [bench.matrix(game, budget, seed) for seed in seeds]
            print(
                game,
                budget,
                estimate([r["normalized_gap"] for r in rows]),
                "uniform",
                rows[0]["uniform_gap"],
            )


def public_game():
    """All public bid histories, with the forced final bid applied by OpenSpiel."""
    game = pyspiel.load_game(
        "goofspiel", {"num_cards": 4, "imp_info": False, "points_order": "ascending"}
    )
    nodes = []

    def add(state):
        index = len(nodes)
        entry = {"value": None, "children": []}
        nodes.append(entry)
        if state.is_terminal():
            a, b = state.returns()
            assert a == -b
            entry["value"] = a
        else:
            assert state.is_simultaneous_node()
            for a in state.legal_actions(0):
                row = []
                for b in state.legal_actions(1):
                    child = state.clone()
                    child.apply_actions([a, b])
                    row.append(add(child))
                entry["children"].append(row)
        return index

    add(game.new_initial_state())
    return nodes


def gap(nodes, policies):
    """Each best response observes past bids only. Maximize after averaging over the opponent."""
    values = np.zeros((len(nodes), 2))
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        if node["value"] is not None:
            values[i] = node["value"]
            continue
        child = values[node["children"]]
        if policies is None:
            values[i] = child[:, :, 0].mean(1).max(), child[:, :, 1].mean(0).min()
        else:
            p, q = policies[i]
            for policy in (p, q):
                assert min(policy) >= 0 and math.isclose(sum(policy), 1.0)
            values[i] = (child[:, :, 0] @ q).max(), (p @ child[:, :, 1]).min()
    return values[0, 0] - values[0, 1]


def goofspiel(seeds):
    nodes = public_game()
    data = json.dumps(nodes, separators=(",", ":"))
    print("Goofspiel states", len(nodes), "uniform gap", gap(nodes, None))
    for budget in (256, 4096):
        values = []
        for seed in seeds:
            rows = bench.rust("public", budget, seed, data)
            values.append(gap(nodes, {r["id"]: r["policy"] for r in rows}))
        print("Goofspiel", len(values), budget, estimate(values))


def nim_records():
    # The C++ bindings expose the root children. Inspect them outside any timing.
    for size in (64, 4096, 65536):
        game = pyspiel.load_game("nim", {"pile_sizes": str(size), "is_misere": False})
        for budget in (4, 64):
            evaluator = pyspiel.RandomRolloutEvaluator(1, 1)
            bot = pyspiel.MCTSBot(
                game, evaluator, 2.0, budget + 1, 1024, False, 1, False
            )
            children = bot.mcts_search(game.new_initial_state()).children
            counts = [c.explore_count for c in children]
            assert len(counts) == size and sum(counts) == budget
            yield [size, budget, len(counts), sum(c > 0 for c in counts)]


def root_records():
    for size, budget, records, visited in nim_records():
        print("MCTSBot", size, budget, "records", records, "visited", visited)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=128)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("need at least two seeds")
    seeds = range(101, 101 + args.seeds)
    poker(seeds)
    joint(seeds)
    root_records()
    goofspiel(seeds[:32])


if __name__ == "__main__":
    main()
