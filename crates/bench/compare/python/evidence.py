"""Attach independent OpenSpiel observations to raw Rust results."""

import argparse
import json
import multiprocessing
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import openspiel_bench as othello
import pyspiel
import sampled_bench as sampled
import trials
import validate_sampled as check

BIN = Path(__file__).resolve().parents[1] / "target/release"


def replay(task):
    row, budgets = task
    p = row["position"]
    state = othello.GAME.new_initial_state()
    for move in p["moves"]:
        if move not in state.legal_actions():
            raise ValueError("illegal history")
        state.apply_action(move)
    if sorted(m for m, _ in p["values"]) != sorted(state.legal_actions()):
        raise ValueError("OpenSpiel disagrees with the legal moves")
    return [othello.bot(b, row["seed"]).step(state) for b in budgets]


def panel(threads, count, empties):
    exe = BIN / "arbolearn-compare"
    raw = subprocess.check_output(
        [exe, "panel", str(count), str(empties), str(trials.SEED), str(threads)]
    )
    data = json.loads(raw)
    tasks = [(r, data["budgets"]) for r in data["rows"]]
    with multiprocessing.get_context("spawn").Pool(threads) as pool:
        moves = pool.map(replay, tasks, chunksize=16)
    for row, actions in zip(data["rows"], moves, strict=True):
        row["choices"]["open_spiel"] = actions
    return dict(data, binary=trials.sha(exe), workers=threads)


def policies():
    game = pyspiel.load_game("kuhn_poker")
    states = sampled.roots(game)
    solver = pyspiel.CFRPlusSolver(game)
    for _ in range(1024):
        solver.evaluate_and_update_policy()
    seeds = range(101, 229)
    tests = []

    def test(name, player, budget, scores):
        tests.append(
            {"game": name, "player": player, "budget": budget, "scores": scores}
        )

    for budget in (128, 1024):
        for player in ("sampled", "open_spiel"):
            scores = [
                sampled.kuhn(game, states, budget, s, player)["exploitability"]
                for s in seeds
            ]
            test("kuhn", player, budget, scores)
    for matrix in ("matrix_rps", "matrix_brps"):
        for budget in (256, 4096, 16384):
            scores = [
                sampled.matrix(matrix, budget, s)["normalized_gap"] for s in seeds
            ]
            test(matrix, "sampled", budget, scores)
    nodes = check.public_game()
    tree = json.dumps(nodes, separators=(",", ":"))
    for budget in (256, 4096):
        scores = []
        for s in seeds[:32]:
            rows = sampled.rust("public", budget, s, tree)
            scores.append(check.gap(nodes, {r["id"]: r["policy"] for r in rows}))
        test("goofspiel", "sampled", budget, scores)
    return {
        "binary": trials.sha(sampled.BINARY),
        "first_seed": seeds.start,
        "tests": tests,
        "goof_uniform": check.gap(nodes, None),
        "kuhn_cfr_plus": pyspiel.exploitability(game, solver.average_policy()),
        "nim": list(check.nim_records()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("panel", "policies"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--count", type=int, default=1600)
    parser.add_argument("--empties", type=int, default=11)
    args = parser.parse_args()
    data = (
        policies()
        if args.experiment == "policies"
        else panel(args.threads, args.count, args.empties)
    )
    data.update(
        schema=1,
        architecture=platform.machine(),
        python=platform.python_version(),
        open_spiel=version("open_spiel"),
        numpy=version("numpy"),
    )
    print(json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
