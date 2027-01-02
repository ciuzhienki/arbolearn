"""OpenSpiel's C++ `MCTSBot` through its Python bindings, with the defaults of its example: UCT with c = 2, one random rollout per leaf, and MCTS-Solver.

usage: openspiel_bench.py timing <dir> <date> <machine> | strength <dir> <date> <machine> <processes> | memory <dir> <index> <budget>
"""

import multiprocessing
import subprocess
import sys
import time
from importlib.metadata import version

import common
import pyspiel

GAME = pyspiel.load_game("othello")
NOTE = "C++ MCTSBot, driven from Python"


def state_of(moves):
    state = GAME.new_initial_state()
    for m in moves:
        state.apply_action(m)
    return state


def bot(budget, seed):
    evaluator = pyspiel.RandomRolloutEvaluator(1, seed)
    return pyspiel.MCTSBot(GAME, evaluator, 2.0, budget, 4000, True, seed, False)


def speed(midgames, budget):
    bot(min(budget, 100), 0).step(state_of(midgames[0]["moves"]))
    total = 0.0
    for i, p in enumerate(midgames):
        b, s = bot(budget, i + 1), state_of(p["moves"])
        start = time.perf_counter()
        b.step(s)
        total += time.perf_counter() - start
    return budget * len(midgames) / total


def timing(directory, date, machine):
    ctx = common.Context("open_spiel", version("open_spiel"), date, machine)
    midgames = common.positions(directory, "midgames-40.json")
    for budget in (800, 10_000):
        ctx.emit("visits_per_second", budget, 1, speed(midgames, budget), note=NOTE)
    samples = []
    for index in range(min(5, len(midgames))):
        out = subprocess.run(
            [sys.executable, __file__, "memory", directory, str(index), "10000"],
            check=True,
            capture_output=True,
            text=True,
        )
        samples.append(float(out.stdout.strip()))
    ctx.emit("bytes_per_visit", 10_000, 1, sum(samples) / len(samples), note=NOTE)


def hit(task):
    """Whether the bot plays an optimal move in one endgame; the seed is the index of the position."""
    index, endgame, budget = task
    return common.optimal(
        endgame, bot(budget, index + 1).step(state_of(endgame["moves"]))
    )


def strength(directory, date, machine, processes):
    ctx = common.Context("open_spiel", version("open_spiel"), date, machine)
    endgames = common.positions(directory, "endgames-14.json")
    processes = min(processes, len(endgames))
    with multiprocessing.get_context("fork").Pool(processes) as pool:
        for budget in (64, 256, 1024):
            hits = sum(
                pool.map(
                    hit, [(i, e, budget) for i, e in enumerate(endgames)], chunksize=16
                )
            )
            ctx.strength(budget, hits, len(endgames), note=NOTE)


def memory(directory, index, budget):
    p = common.positions(directory, "midgames-40.json")[index]
    b, s = bot(budget, index + 1), state_of(p["moves"])
    before = common.peak_memory()
    b.step(s)
    print((common.peak_memory() - before) / budget)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["timing", directory, date, machine]:
            timing(directory, date, machine)
        case ["strength", directory, date, machine, processes]:
            strength(directory, date, machine, int(processes))
        case ["memory", directory, index, budget]:
            memory(directory, int(index), int(budget))
        case _:
            sys.exit(__doc__)
