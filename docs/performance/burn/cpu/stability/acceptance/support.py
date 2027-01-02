"""Compute the worst paired loss from the support of the common disturbance."""

import accept

NOISE = {
    "lake": (0.1, 0.5, 0.9),
    "cliff": (0.5,),
    "inventory": (0.05, 0.2, 0.5, 0.8, 0.95),
}


def integer_bound(task, challenger, base, horizon=256):
    start = accept.SUPPORT[task][0]
    calls = {}

    def visit(s, p, u):
        if s not in p:
            return -1, 0
        key = (s, p[s], u)
        if key not in calls:
            j, r = accept.step(task, *key)
            ticks = round(20 * r)
            assert abs(20 * r - ticks) < 1e-10
            calls[key] = (j, ticks)
        return calls[key]

    root = (start, start)
    graph = {}
    todo = [root]
    while todo:
        node = todo.pop()
        if node in graph:
            continue
        graph[node] = []
        for u in NOISE[task]:
            a, ra = visit(node[0], challenger, u)
            b, rb = visit(node[1], base, u)
            graph[node].append((rb - ra, (a, b)))
            todo.append((a, b))
    # Exact 19/20 discount, integer reward ticks of size 1/20.
    scores = dict.fromkeys(graph, 0)
    scale = 1
    for _ in range(horizon):
        scores = {
            s: max(scale * loss + 19 * scores[child] for loss, child in edges)
            for s, edges in graph.items()
        }
        scale *= 20
    return scores[root], len(calls), len(graph) * len(NOISE[task]) * horizon
