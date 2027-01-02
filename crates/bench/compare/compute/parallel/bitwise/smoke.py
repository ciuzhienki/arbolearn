"""Run a small hardware sanity check on hand-defined coefficients only."""

import json

from solver import (
    DIRECT,
    FULL,
    NEWTON,
    SPARSE,
    H,
    audit,
    complete,
    device,
    engine,
    fingerprint,
    require,
    verify,
)


def synthetic(period):
    left = (0.5, 0.0, 0.0, 0.0, 0.0)
    right = (0.25, 0.0, -(2**-12), 0.0, 1.0)
    reset = (0.25, 1.0, 1.0, 0.0, 0.0)
    if period == 1:

        def row(t, s):
            v = t * 11 + s * 17
            return (
                (5 * v + 1) % 15 / 16 + 1 / 16,
                (7 * v) % 19 / 16 - 0.5,
                (11 * v) % 29 / 32 - 0.375,
                1.0 - s,
                (63 - 62 * s) / 64,
            )

        return [(row(t, 0), row(t, 1)) for t in range(H)], (0.375, -0.125), 0.25
    if period == 2:
        row = (0.5, 0.0, 0.0, 1.0, 0.0)
        return [(row, row)] * H, (0.0, -0.0), 0.25
    return (
        [
            (left, reset if period and ((H - t + 7) // 8) % period == 0 else right)
            for t in range(H)
        ],
        (0.0, 1.0),
        2**-24,
    )


def exercise(gpu, packet):
    from packing import pack

    rows, tail = pack(packet)
    b = len(packet)
    result = {}
    for spec in (FULL, NEWTON, DIRECT, SPARSE):
        with engine.Batch(gpu, H, b, spec) as batch:
            batch.setup(rows, tail)
            complete(gpu, batch.host)
            result[spec.method] = fingerprint(batch.output)
    require(result["direct"] == result["sparse"] == result["full"], "original serial")
    tests = audit(gpu, rows, tail, {})
    verify(tests, b, result["full"], result["newton"])
    require(tests["sparse_stats"]["counts"][0] > 0, "missing dirty case")
    return result


if __name__ == "__main__":
    with device() as gpu:
        for b in (1, 32):
            print(
                b,
                exercise(
                    gpu, [synthetic([1, 2, 5, 6, 7, 8, 9, 0][j % 8]) for j in range(b)]
                ),
            )
        print(json.dumps(gpu.info))
