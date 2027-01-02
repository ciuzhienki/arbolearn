"""Run synthetic hardware checks with independent indexing. No forecast labels."""

import hashlib
import json
from itertools import pairwise
from math import isfinite

import smoke
from block_pack import chronological, to_blocks
from engine import Batch, Spec
from packing import pack
from runtime import device, submit


def run(gpu, chains, spec):
    h, b = len(chains[0][0]), len(chains)
    data, tail = pack(chains)
    with Batch(gpu, h, b, spec) as batch:
        batch.setup(data, tail)
        submit(batch.host)
        gpu.sync()
        values = batch.output
        assert all(isfinite(x) for x in values)
        if not spec.stride:
            return values
        l = spec.stride
        m = h // l
        assert batch.copy("packed").tobytes() == to_blocks(data, h, b, l).tobytes()
        assert (
            chronological(batch.copy("values"), h, b, l).tobytes() == values.tobytes()
        )
        links = batch.copy("links")
        assert all(isfinite(x) for x in links)
        repeats = hashlib.sha256(values).digest()
        submit(batch.solve)
        gpu.sync()
        assert (
            hashlib.sha256(chronological(batch.copy("values"), h, b, l)).digest()
            == repeats
        )
        assert links == batch.copy("links")
        result = []
        for i in range(b):
            decisions = [
                tuple(values[(t * 6 + k) * b + i] for k in range(6)) for t in range(h)
            ]
            info = [
                tuple(links[(3 * i + k) * m + j] for k in range(3)) for j in range(m)
            ]
            assert info[-1][0] == tail[b + i] and info[-1][2] == 0.0
            assert all(x[2] == x[0] - y[1] for x, y in pairwise(info))
            result.append((decisions, info))
        return result


def checks(gpu):
    def solve(chains, stride, rounds, method, start):
        return run(gpu, chains, Spec(method, stride, rounds, start))

    smoke.check(solve)
    for h, b, l in [
        (128, 1, 64),
        (128, 32, 4),
        (512, 3, 16),
        (2048, 32, 8),
        (2048, 256, 64),
    ]:

        def model(i, n=h):
            rows = []
            for t in range(n):
                r = ((t * 79 + i * 17) % 257 - 128) / 256
                p = (i % 29 + 1) / 32
                # The same continuation probability for both actions fixes the gap.
                rows.append(
                    ((p, r, r + 0.5, 0.125, 0.125), (1 - p, r + 1, r, 0.5, 0.5))
                )
            return rows, (0.5, -0.25), 0.25

        examples = [model(i) for i in range(b)]
        exact = run(gpu, examples, Spec("full"))
        root = run(gpu, examples, Spec("root"))
        assert exact[: 6 * b] == root
        for i, (values, _) in enumerate(solve(examples, l, 1, "newton", 2)):
            for t, fields in enumerate(values):
                assert fields[2:4] == (0.5, -1.0)
                for j, number in enumerate(fields):
                    assert abs(number - exact[(6 * t + j) * b + i]) <= 1e-8
    unit = 2.0**-60
    trigger = (0.5, 0.0, 0.0, 1.0, 0.0)
    left = (0.5, 0.0, 2 * unit, 0.0, 0.0)
    right = (0.75, 1.0, -1.0, 0.0, 0.0)
    chains = [([(trigger, trigger)] * 2047 + [(left, right)], (0.0, 0.0), 2.0)]
    ((values, links),) = solve(chains, 8, 4, "newton", 2)
    assert all(x[2] == 0.0 for x in links)
    print(
        "Analytic positive gap near 2^-60 with zero defects, device gaps",
        values[-2][2:4],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("this check needs assertions")
    with device() as cu:
        checks(cu)
        print(json.dumps(cu.info, sort_keys=True))
