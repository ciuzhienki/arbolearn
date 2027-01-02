"""Separate candidate omissions from errors in ranking evaluated moves.

Run with the release native wheel and NumPy. Only the explicit controls with exact estimates feed values from the oracle to the search. Scores use the same roots as planners.py.
"""

import argparse

import numpy as np
from _timing import check
from arbolearn_native import Table
from planners import task, verify


def measure(width, rows, options):
    data, q = task(width)
    table = Table.from_columns(**data, **options)
    ids = np.arange(rows)
    reference = q[:rows]
    best = reference.max(-1)
    print(f"{rows} roots, {width} actions")
    for candidates, depth, transform in dict.fromkeys(
        [
            (16, None, "gumbel"),
            (width, None, "gumbel"),
            (width, 1, "gumbel"),
            (width, 2, "gumbel"),
            (width, 4, "gumbel"),
            (width, None, "standardized"),
        ]
    ):
        previous = None
        print(f"{transform}, {candidates} candidates, depth {depth}")
        for budget in (16, 32, 64, 128, 256):
            result = table.search(
                ids,
                budget=budget,
                transform=transform,
                candidates=candidates,
                max_depth=depth,
                arrays=True,
            )
            verify(result, rows, width, budget)
            seen = result.visits > 0
            if not seen[ids, result.action].all():
                raise ValueError("unvisited recommendation")
            ceiling = np.where(seen, reference, -np.inf).max(-1)
            chosen = reference[ids, result.action]
            omitted = best - ceiling
            ranking = ceiling - chosen
            regret = best - chosen
            np.testing.assert_allclose(omitted + ranking, regret, atol=1e-12, rtol=0)
            change = ""
            if previous is not None:
                change = (
                    f", improved {np.count_nonzero(chosen > previous)},"
                    f" worsened {np.count_nonzero(chosen < previous)}"
                )
            previous = chosen
            print(
                f"{budget} visits, best {np.mean(regret == 0):.2%}, "
                f"covered {np.mean(omitted == 0):.2%}, "
                f"regret {regret.mean():.6f}, omitted {omitted.mean():.6f}, "
                f"ranking {ranking.mean():.6f}{change}",
                flush=True,
            )


def interior(width, rows, options):
    """Duplicate only the roots so interventions cannot affect their priors."""
    base, q = task(width)
    ids = np.arange(rows)
    roots = ids + len(q)
    reference = q[:rows]
    best = reference.max(-1)
    rewards = base["reward"][..., 0]
    first = np.argmax(rewards, axis=1)
    immediate = base["value"][:, 0]
    exact = q.max(-1)
    # Build positive priors that change the first interior choice while barely changing the magnitude of the prior term in later comparisons.
    tilted = np.ones_like(q)
    tilted[np.arange(len(q)), first] += 1e-6
    second = rewards + base["discount"] * immediate[base["child"]]
    guided = np.exp(8 * (second - second.max(-1, keepdims=True)))
    for label, estimate, prior in [
        ("immediate uniform", immediate, base["priors"]),
        ("immediate tilted", immediate, tilted),
        ("immediate guided", immediate, guided),
        ("exact uniform", exact, base["priors"]),
        ("exact guided", exact, guided),
    ]:
        data = dict(base, value=estimate[:, None])
        merged = {
            name: np.concatenate((prior if name == "priors" else array, array[:rows]))
            for name, array in data.items()
        }
        table = Table.from_columns(**merged, **options)
        print(f"{width} actions, interior {label}")
        for depth, budget in [(1, width), (2, 64), (None, 64), (None, 256)]:
            result = table.search(
                roots,
                budget=budget,
                transform="gumbel",
                candidates=width,
                max_depth=depth,
                arrays=True,
            )
            verify(result, rows, width, budget)
            regret = best - reference[ids, result.action]
            if depth == 1:
                one = (
                    rewards[:rows]
                    + base["discount"][:rows] * estimate[base["child"][:rows]]
                )
                np.testing.assert_allclose(
                    result.qvalues[..., 0], one, atol=1e-12, rtol=0
                )
                np.testing.assert_array_equal(result.action, one.argmax(-1))
            print(
                f"depth {depth}, {budget} visits, best {np.mean(regret == 0):.2%}, "
                f"regret {regret.mean():.6f}, "
                f"mean Q error {np.mean(np.abs(reference - result.qvalues[..., 0])):.6f}",
                flush=True,
            )

    # With a frozen value at each decision we can independently compile lambda returns into an ordinary table. Compare every field to the runtime transform.
    table = Table.from_columns(**base, **options)
    for decay in [0.0, 0.25, 0.5, 0.75, 1.0]:
        transformed = dict(
            base,
            reward=base["reward"]
            + ((1 - decay) * base["discount"])[..., None]
            * base["value"][base["child"]],
            discount=decay * base["discount"],
        )
        oracle = Table.from_columns(**transformed, **options)
        for budget in (64, 256):
            settings = {
                "budget": budget,
                "transform": "gumbel",
                "candidates": width,
                "arrays": True,
            }
            result = table.search(ids, trace_decay=decay, **settings)
            check(oracle.search(ids, **settings), result)
            regret = best - reference[ids, result.action]
            if decay == 0.0:
                np.testing.assert_allclose(
                    result.qvalues[..., 0], second[:rows], atol=1e-12, rtol=0
                )
            print(
                f"lambda {decay}, {budget} visits, best {np.mean(regret == 0):.2%}, "
                f"regret {regret.mean():.6f}",
                flush=True,
            )

    # Exercise the public option when the same prior should also guide the root.
    table = Table.from_columns(**base, lookahead=0.125, **options)
    expected = guided / guided.sum(-1, keepdims=True)
    prior = table.search(ids, budget=0, arrays=True).improved
    np.testing.assert_allclose(prior, expected[:rows], atol=1e-12, rtol=0)
    print(f"{width} actions, lookahead at every decision")
    for budget in (0, 16, 32, 64, 128, 256):
        result = table.search(
            ids, budget=budget, transform="gumbel", candidates=16, arrays=True
        )
        verify(result, rows, width, budget)
        regret = best - reference[ids, result.action]
        print(
            f"{budget} visits, best {np.mean(regret == 0):.2%}, "
            f"regret {regret.mean():.6f}",
            flush=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", type=int)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    if args.workers < 1 or (args.cuda is not None and args.workers > 1):
        cli.error("use a positive worker count and one worker for CUDA")
    for width, rows in [(2, 1024), (8, 256), (32, 256)]:
        measure(width, rows, vars(args))
    interior(32, 256, vars(args))


if __name__ == "__main__":
    main()
