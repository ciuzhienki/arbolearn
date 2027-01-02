"""Collect labeled source episodes and rank target routes from observable data."""

import subprocess
from collections import Counter
from itertools import combinations, product

from common import CASES, EVIDENCE, Draw, policies, require

ARMS = range(8)
PAIRS = tuple(combinations(ARMS, 2))
# Internal observations are the action prefixes. Only equality of leaves matters.
TEMPLATE = "01123124"
ELIGIBLE = tuple(i for i in ARMS if TEMPLATE.count(TEMPLATE[i]) == 1)


def number(labels):
    table = {}
    return "".join(str(table.setdefault(x, len(table))) for x in labels)


def route_maps(source, target):
    """Try every possible exchange of the children at each internal node."""
    sizes = {5: [1] * 5, 4: [1, 1, 1, 2], 3: [1, 1, 3]}[len(set(target))]
    for flip in product((0, 1), repeat=7):
        mutation = tuple(
            i ^ ((flip[0] << 2) | (flip[1 + i // 4] << 1) | flip[3 + i // 2])
            for i in ARMS
        )
        destinations = {}
        for i, j in enumerate(mutation):
            if destinations.setdefault(source[i], target[j]) != target[j]:
                break
        else:
            if sorted(Counter(destinations.values()).values()) == sizes:
                yield mutation


def episodes(draw, graph, paid, quality, collector):
    actions = []
    learner = 0
    for _ in ARMS:
        if collector == 0 and draw(100) < quality:
            route = graph.index(paid[draw(2)])
        elif collector == 1:
            route = learner
        else:
            route = draw(8)
        hit = draw(100) >= 15 and graph[route] in paid
        actions.append(route + 8 * hit)
        if collector == 1 and not any(x > 7 for x in actions):
            learner += 1
    return "".join(f"{x:x}" for x in actions)


def generate(seed, blind):
    """Only the generator and the instructor see physical identities."""
    draw = Draw(seed)
    graphs = [draw.graph() for _ in range(4)]
    eligible = list(ELIGIBLE)
    spare = eligible.pop(draw(3))
    moved = eligible.copy()
    moved[draw(2)] = spare
    scenes = []
    for role, (graph, labels) in enumerate(graphs[:3]):
        observed = number(labels[7 + int(TEMPLATE[i])] for i in graph)
        words = episodes(draw, graph, eligible, 35 if seed % 2 else 90, role)
        scenes.append((observed, words))
    target, labels = graphs[-1]
    keys = list(labels[7:])
    combined = {keys.pop(draw(len(keys))) for _ in range(2)}
    cases = []
    for level in range(2 if blind else 1):
        if level:
            combined.add(keys.pop(draw(len(keys))))
        endpoints = [labels[7 + int(TEMPLATE[i])] for i in target]
        sensor = number(-1 if x in combined else x for x in endpoints)
        rewards = [
            sum(1 << i for i, plan in enumerate(target) if plan in payment)
            for payment in (eligible, moved)[: 2 if blind else 1]
        ]
        cases.append((sensor, rewards))
    return scenes, cases


def remap(traces, mapping):
    return "".join(
        f"{mapping[v % 8] + (v & 8):x}" for word in traces for v in [int(word, 16)]
    )


def prepare(scenes):
    mappings = []
    pooled = ""
    for graph, words in scenes:
        (g,) = route_maps(graph, TEMPLATE)
        mappings.append(g)
        pooled += remap(words, g)
    return mappings, pooled


def fit(exe, batch):
    """Run one process on all source cases. It never receives target information."""
    requests = []
    for scenes, _, (_, pooled) in batch:
        for graph, words in [*scenes, (TEMPLATE, pooled)]:
            requests.append(f"{graph} {words}\n")
    result = subprocess.run(
        [exe], input="".join(requests).encode(), stdout=subprocess.PIPE, check=True
    )
    lines = result.stdout.decode("ascii").splitlines()
    require(len(lines) == len(requests) and all(len(x) == 4 for x in lines), "fit rows")
    return ["".join(lines[k : k + 4]) for k in range(0, len(lines), 4)]


def evidence(signature, mappings, pooled):
    flags = bytes.fromhex(signature)
    separate = {
        g[j]
        for i, g in enumerate(mappings)
        for j in ARMS
        if (flags[2 * i + 1] >> j) & 1
    }
    root = {i for i in ARMS if flags[6] & (1 << i)}
    lifted = {i for i in ARMS if flags[7] & (1 << i)}
    hits = {int(x, 16) - 8 for x in pooled if int(x, 16) >= 8}
    require(
        root <= lifted <= hits and separate <= hits <= set(ELIGIBLE) and len(hits) <= 2,
        "unwitnessed or excess skill",
    )
    return dict(zip(EVIDENCE, (set(), separate, lifted, root, hits), strict=True))


def project(sensor, retained):
    maps = tuple(route_maps(TEMPLATE, sensor))
    require(bool(maps), "incompatible sensor")
    proposals = {}
    for name, found in retained.items():
        proposals[name] = [
            (1 << g[x]) | (1 << g[y])
            for x, y in combinations(ELIGIBLE, 2)
            if found <= {x, y}
            for g in maps
        ]
    return maps, proposals


def counts(models):
    return [sum((x >> i) & 1 for x in models) for i in ARMS]


def value_query(models):
    def score(j):
        expected = 0
        for hit in (0, 1):
            possible = [m for m in models if (m >> j) & 1 == hit]
            c = counts(possible)
            expected += sum(max(c[x], c[y]) for x, y in PAIRS)
        return expected

    return max(ARMS, key=score)


def policy(models, baseline, mode, fraction, read):
    """An isolated decision can request only its own reward from read."""
    if mode == "target":
        return 0, [2 * read(0)] + [1] * 7, False
    marginal = counts(models)
    if mode == "before":
        return None, marginal, False
    if mode == "value":
        probe = value_query(models)
    elif mode == "zero":
        probe = 0
    else:
        probe = min(ARMS, key=lambda j: abs(4 * marginal[j] - fraction * len(models)))
    answer = read(probe)
    if mode == "local":
        marginal[probe] = answer * len(models)
        return probe, marginal, False
    compatible = [h for h in models if (h >> probe) & 1 == answer]
    fallback = not compatible
    if fallback:
        compatible = [h for h in baseline if (h >> probe) & 1 == answer]
    require(bool(compatible), "observation outside public reward family")
    return probe, counts(compatible), fallback


def encode(reward, decision):
    probe, scores, fallback = decision
    played = "-" if probe is None else f"{probe + 8 * ((reward >> probe) & 1):x}"
    order = [sum(x < y for x in scores) for y in scores]
    hit = [(reward >> i) & 1 for i in ARMS]
    points = 0
    for i, j in PAIRS:
        if scores[i] == scores[j]:
            points += hit[i] + hit[j]
        else:
            points += 2 * hit[i if scores[i] > scores[j] else j]
    best = [hit[i] for i in ARMS if scores[i] == max(scores)]
    ranks = "".join(map(str, order))
    return f"{played}{ranks}{points:02}{sum(best)}{len(best)}{int(fallback)}"


def profile(proposals, reward):
    distinct = sorted(set(proposals))
    separating = distinct[0] ^ distinct[1] if len(distinct) == 2 else 0
    return f"{len(proposals)}/{len(distinct)}/{int(reward in distinct)}/{separating}"


def rows(seed, setup, signature, chosen):
    scenes, cases, (mappings, pooled) = setup
    data = [x for scene in scenes for x in scene] + [pooled, signature]
    retained = evidence(signature, mappings, pooled)
    sizes = "".join(str(len(x)) for x in retained.values())
    for sensor, (observed, rewards) in enumerate(cases):
        maps, assignments = project(observed, retained)
        for law, reward in enumerate(rewards):
            reads = {}

            def read(j, table=reads, truth=reward):
                if j not in table:
                    table[j] = (truth >> j) & 1
                return table[j]

            actions = []
            for _, name, mode, t in policies(chosen):
                decision = policy(
                    assignments.get(name), assignments["structure"], mode, t, read
                )
                actions.append(encode(reward, decision))
            row = [
                str(seed),
                CASES[2 * sensor + law],
                *data,
                sizes,
                observed,
                f"{reward:02x}",
                str(len(maps)),
                ",".join(profile(v, reward) for v in assignments.values()),
                str(len(reads)),
                *actions,
            ]
            yield "\t".join(row) + "\n"


def collect(exe, tag, start, n, chosen):
    batch = []
    for seed in range(start, start + n):
        scenes, cases = generate(seed, tag in ("a", "b"))
        batch.append((scenes, cases, prepare(scenes)))
    for i, signature in enumerate(fit(exe, batch)):
        yield from rows(start + i, batch[i], signature, chosen)
