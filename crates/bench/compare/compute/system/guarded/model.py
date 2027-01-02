"""Count the work of every discarded projection table and its replacement updates."""

import sys
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

if Path(__file__).with_name("model_base.py").exists():
    import model_base as prior
else:
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    from window import model as prior

ARMS, CASES, CONTROLS = prior.ARMS, prior.CASES, prior.CONTROLS
SPANS, SIZES = prior.SPANS, prior.SIZES
PARAMS, STEPS = prior.PARAMS, prior.STEPS
dimensions, require = prior.dimensions, prior.require


def ledger(rows, arm, spans):
    counts = prior.ledger(rows, arm, spans)
    counts.update(discarded_tables=0, fallback_updates=0, discarded_bytes=0, payload=0)
    for first in range(0, STEPS, prior.BLOCK):
        width, _, _ = rows[first]
        require(width in SIZES, "invalid width")
        step, _ = prior.choose(rows, first, arm, spans)
        if not step:
            continue
        for table in range(first, first + prior.BLOCK, step):
            end = table + step
            cuts = [t for t in prior.CUTS if table < t < end and arm == "resume"]
            for begin, stop in pairwise([table, *cuts, end]):
                size = len(set.union(*(states for _, states, _ in rows[begin:end])))
                if size == 1:
                    # The lookup already happened. Replace only the actual projections.
                    affected = rows[begin:stop]
                    refresh = 1 + sum(t % 28 == 0 for t in range(begin + 1, stop))
                    reserved = 4 * 13 * 13 + 8 * ((2 * width + 1) * (end - begin) + 1)
                    counts["discarded_bytes"] = max(counts["discarded_bytes"], reserved)
                    counts["discarded_tables"] += 1
                    counts["fallback_updates"] += len(affected)
                    counts["tables"] -= 1
                    counts["indexed"] -= len(affected)
                    counts["refreshes"] -= refresh
                    counts["hidden"] += 3 * width * len(affected) - (
                        len(affected) + refresh
                    )
                    counts["heads"] += sum(
                        n + 2 * legal for n, _, legal in affected
                    ) - 5 * (len(affected) + refresh)
                else:
                    arrays = 4 * (150 * size + PARAMS)
                    indices = 8 * ((2 * width + 1) * (end - begin) + 1)
                    counts["payload"] = max(counts["payload"], arrays + indices)
    return counts


@lru_cache(maxsize=700)
def sample(seed, task, spans):
    digest, rows = prior.replay(seed, task)
    arms = (*ARMS, "resume") if spans else CONTROLS
    return digest, {a: ledger(rows, a, spans) for a in arms}
