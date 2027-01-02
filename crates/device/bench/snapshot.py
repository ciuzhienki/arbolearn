"""Measure search with an explicit training rule, including all transfers."""

import argparse
import statistics

import numpy as np
from _timing import milliseconds
from arbolearn_native import RootBatch, Table


def compare(rows, width, visits, repeat, cuda, workers):
    rng = np.random.default_rng(30191)
    states = 17
    q = rng.normal(size=(states, width, 1))
    shape = (states, width)
    model = Table.from_columns(
        player=[0] * states,
        value=np.zeros((states, 1)),
        legal=np.ones(shape, bool),
        priors=rng.uniform(0.1, 1.0, size=shape),
        child=rng.integers(0, states, size=shape),
        reward=q,
        discount=np.full(shape, 0.95),
        workers=workers,
        cuda=cuda,
    )
    inputs = rng.integers(0, states, size=rows).tolist()
    options = {"budget": visits, "max_depth": min(4, visits)}
    targets = {"arrays": True, "workers": workers, "temperature": 0.25}

    def direct():
        return model.search(inputs, targets_for=0, **options).targets(**targets)

    def round_trip():
        report = model.search(inputs, arrays=True, **options)
        batch = RootBatch(
            report.qvalues[:, :, 0], eligible=report.visits > 0, cuda=cuda
        )
        return batch.targets(**targets)

    reference = round_trip()
    costs = {"direct": [], "round_trip": []}
    calls = [("direct", direct), ("round_trip", round_trip)]
    for i in range(repeat + 1):
        for key, run in calls:
            elapsed, output = milliseconds(run)
            for x, y in zip(output, reference, strict=True):
                np.testing.assert_allclose(
                    x, y, atol=2e-12, rtol=2e-12, equal_nan=False
                )
            if i:
                costs[key].append(elapsed)
            del output
        calls.reverse()
    ratios = [b / a for a, b in zip(costs["direct"], costs["round_trip"], strict=True)]
    print(
        f"batch={rows} width={width} visits={visits} cuda={cuda} workers={workers} "
        f"direct_ms={statistics.median(costs['direct']):.4f} "
        f"round_trip_ms={statistics.median(costs['round_trip']):.4f} "
        f"paired_ratio={statistics.median(ratios):.3f} faster={sum(r > 1 for r in ratios)}/{repeat}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--cuda", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (
        args.repeat < 1
        or args.workers < 1
        or (args.cuda is not None and args.workers != 1)
    ):
        parser.error("use positive repeats and workers, and one worker on CUDA")
    for batch, width, budget in [
        (32, 8, 16),
        (512, 24, 32),
        (4096, 64, 16),
        (1024, 512, 8),
    ]:
        compare(batch, width, budget, args.repeat, args.cuda, args.workers)


if __name__ == "__main__":
    main()
