"""Replay the disagreement index and score both actions against exact continuations."""

import argparse
import math
import subprocess
from collections import defaultdict
from itertools import islice
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
WAVES = HERE.parent / "waves"
ORACLE = run_path(str(WAVES / "oracle.py"))

# Panel, width, budget, and actual method. Only root identifiers are stored.
CASES = {
    ("a", 4, 32, "P16"): (537, 2024, 2142),
    ("a", 4, 32, "T16"): (2037, 2244, 2250),
    ("a", 4, 128, "T16"): (1269, 1356, 2024, 2229, 2250, 2255),
    ("b", 4, 32, "P16"): (1744, 2083, 2128, 2145),
    ("b", 4, 32, "T16"): (529, 564, 575, 1407, 1754),
    ("b", 4, 128, "T16"): (564, 1736, 1885, 2120),
    ("b", 32, 32, "T4"): (544,),
    ("b", 32, 128, "T16"): (395, 701, 740),
    ("b", 32, 128, "T4"): (575, 800),
}


def cases():
    layout = run_path(str(WAVES / "workload.py"))
    maps = layout["workloads"](layout["load"](WAVES / "reveals.json"))
    games = {}
    for (panel, width, budget, method), roots in CASES.items():
        seed = maps[f"{panel}-{width}-{budget}-1024"][3]
        if seed not in games:
            game = ORACLE["Game"](width, seed)
            keys = dict(islice(ORACLE["starts"](seed, len(game.pairs)), 1024))
            games[seed] = game, keys
        game, keys = games[seed]
        for root in roots:
            yield game, (width, budget, seed, root, keys[root], method)


def trace(game, state, links):
    """Recover each path and its sample in exact player-zero ticks."""
    nodes = [((), state, 0, 1)]
    samples = []
    for link in links:
        parent, a = map(int, link.split("."))
        path, origin, total, sign = nodes[parent]
        reward, child = game.row(origin)[0][a]
        path = (*path, a)
        total += sign * reward
        sign *= game.sign
        nodes.append((path, child, total, sign))
        samples.append((path, total + sign * game.row(child)[2]))
    assert len({p for p, _ in samples}) == len(samples)
    return samples


def tied(priors, samples, a, b):
    def evidence(action):
        ticks = [v for p, v in samples if p[0] == action]
        return priors[action], len(ticks), sum(ticks)

    return a != b and evidence(a) == evidence(b)


def step_seven(game, state, samples):
    """Reconstruct the seventh visit to action 7 on Stations start 575."""
    moves, _, prediction = game.row(state)
    gain, child = moves[7]
    node = ORACLE["Node"](game, child)
    scores = {(): prediction}
    errors = 0
    local = []
    for i, (path, value) in enumerate(samples):
        if path[0] == 7:
            if len(local) == 6:
                sigma = math.sqrt(errors / (2 * i))
                assert node.choose(sigma, False) == path[1]
                return local, errors, i, path[1]
            local.append((path, value))
            if len(path) > 1:
                a = path[1]
                node.children[a] = True
                node.count[a] += 1
                node.q[a] += (value - gain - node.q[a]) / node.count[a]
        errors += (value - scores[path[:-1]]) ** 2
        scores[path] = value
    raise ValueError("missing visit")


def classify(game, root, budget, row):
    d, g = int(row[0]), int(row[budget + 1])
    assert d != g and len(row) == 2 * budget + 3
    state = (0, *game.pairs[root])
    priors = game.row(state)[1]
    left = trace(game, state, row[1 : budget + 1])
    right = trace(game, state, row[budget + 2 : -1])
    if left != right:
        i = next(j for j in range(budget) if left[j] != right[j])
        assert tied(priors, left[:i], left[i][0][0], right[i][0][0])
    if sorted(left) == sorted(right):
        assert tied(priors, left, d, g)
        assert float(row[-1]) <= 2**-53
        stage = "identical" if left == right else "permuted"
    else:
        stage = "changed"
        if game.w == 32 and root == 575:
            x, y = (step_seven(game, state, t) for t in (left, right))
            assert x[0] == y[0] and x[1:] == (142, 27, 5) and y[1:] == (142, 26, 24)
    q = game.q[root]
    return stage, (max(q) - q[d], max(q) - q[g])


def review(worker):
    jobs = list(cases())
    requests = "".join(" ".join(map(str, key)) + "\n" for _, key in jobs)
    lines = subprocess.check_output([worker], input=requests, text=True).splitlines()
    mini = lines.pop(0).split()
    assert mini[0] == "1" and mini[7] == "0" and mini[1:7] == mini[8:14]
    assert float(mini[-1]) == math.ulp(1 / 3)
    groups = defaultdict(list)
    for (game, key), line in zip(jobs, lines, strict=True):
        width, budget, _, root, _, method = key
        stage, regrets = classify(game, root, budget, line.split())
        shared = width == 4 and budget == 128
        if method == "T16":
            groups["T16"].append(regrets)
        if method != "T16" or shared:
            groups["C"].append(regrets)
        if shared:
            groups["shared"].append(regrets)
        groups["unique"].append(regrets)
        groups[stage].append(regrets)
    print(
        "group\tn\tdevice_better\ttied\tgeneric_better\tdevice_hits\tgeneric_hits\tdevice_regret\tgeneric_regret"
    )
    for group in ("T16", "C", "shared", "unique", "identical", "permuted", "changed"):
        pairs = groups[group]
        d, g = zip(*pairs)
        print(
            group,
            len(pairs),
            sum(x < y for x, y in pairs),
            sum(x == y for x, y in pairs),
            sum(x > y for x, y in pairs),
            d.count(0),
            g.count(0),
            sum(d),
            sum(g),
            sep="\t",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    review(parser.parse_args().worker.resolve())
