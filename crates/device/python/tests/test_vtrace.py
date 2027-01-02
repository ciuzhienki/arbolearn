"""Independent differential tests for TraceBatch.vtrace."""

import math
import random
import unittest
from os import getenv

from arbolearn_native import AdvantageBatch, TraceBatch, gae, vtrace

try:
    import numpy as np
except ImportError:
    np = None

CUDA = 0 if getenv("ARBOLEARN_TEST_CUDA", getenv("MCTS_TEST_CUDA")) == "1" else None


def _col(m, j, a, b):
    return [[m[t][j]] for t in range(a, b)]


def _forward_vtrace(
    r, d, v, nv, *, target=None, behavior=None, cuts=None, gamma=1.0, trace_decay=1.0
):
    steps, lanes = len(r), len(r[0])
    out = [[0.0] * lanes for _ in range(steps)]
    for j in range(lanes):
        rho = [
            1.0
            if target is None
            else (
                1.0 if target[t][j] >= behavior[t][j] else target[t][j] / behavior[t][j]
            )
            for t in range(steps)
        ]
        delta = [
            rho[t]
            * (
                r[t][j]
                + (
                    0.0
                    if d[t][j] == 0.0 or gamma == 0.0
                    else gamma * d[t][j] * nv[t][j]
                )
                - v[t][j]
            )
            for t in range(steps)
        ]
        for s in range(steps):
            acc, prod = v[s][j], 1.0
            for t in range(s, steps):
                acc += prod * delta[t]
                if (
                    t + 1 == steps
                    or (cuts is not None and cuts[t][j])
                    or d[t][j] == 0.0
                    or gamma == 0.0
                ):
                    break
                prod *= gamma * d[t][j] * trace_decay * rho[t]
            out[s][j] = acc
    return out


class VTraceDifferentialTest(unittest.TestCase):
    @unittest.skipIf(np is None, "requires NumPy")
    def test_parallel_cuts_and_noncontiguous_inputs(self):
        rng = np.random.default_rng(734)
        shape = (512, 71)
        cols = rng.random(size=(6, *shape))[:, :, ::-1]
        arr = cols[:4]
        options = {
            "cuts": cols[2] < 0.05,
            "gamma": 0.97,
            "trace_decay": 0.85,
            "arrays": True,
        }
        for fn in (gae, vtrace):
            if fn is vtrace:
                options.update(target=cols[4], behavior=cols[5])
            single = fn(*arr, **options)
            np.testing.assert_array_equal(single, fn(*arr, workers=3, **options))
            for invalid in (0, -1, 1.5, True):
                with self.assertRaises(ValueError):
                    fn(*arr, workers=invalid)
            with self.assertRaises(ValueError):
                fn(*arr, workers=2, cuda=0)

    def test_shared_predictions_require_exact_equality_on_live_steps(self):
        def states(next_value):
            return TraceBatch.vtrace(
                [[0.0], [0.0]],
                [[1.0], [0.0]],
                [[0.0], [1.0]],
                [[next_value], [float("nan")]],
                cuda=CUDA,
            )

        shared = states(1.0)
        neighbor = math.nextafter(1.0, math.inf)
        distinct = states(neighbor)
        self.assertEqual(shared.input_bytes, 2 * 4 * 8)
        self.assertEqual(distinct.input_bytes, 2 * 5 * 8)
        for precise in (False, True):
            self.assertEqual(shared.run(compensated=precise), [[0.0], [0.0]])
            self.assertEqual(
                distinct.run(compensated=precise), [[neighbor - 1.0], [0.0]]
            )

    def _close(self, got, want, tol=1e-11):
        self.assertEqual(len(got), len(want))
        for rg, rw in zip(got, want):
            self.assertEqual(len(rg), len(rw))
            for a, b in zip(rg, rw):
                self.assertTrue(
                    math.isfinite(a) and math.isclose(a, b, rel_tol=tol, abs_tol=tol),
                    f"{a!r} != {b!r}",
                )

    def _check(
        self, r, d, v, nv, *, target=None, behavior=None, cuts=None, runs=((1.0, 1.0),)
    ):
        batch = TraceBatch.vtrace(
            r, d, v, nv, target=target, behavior=behavior, cuts=cuts, cuda=CUDA
        )
        self.assertIsInstance(batch, TraceBatch)
        self.assertEqual(batch.shape, (len(r), len(r[0])))
        res = []
        for g, lam in runs:
            got = batch.run(gamma=g, trace_decay=lam)
            self._close(
                vtrace(
                    r,
                    d,
                    v,
                    nv,
                    target=target,
                    behavior=behavior,
                    cuts=cuts,
                    gamma=g,
                    trace_decay=lam,
                    cuda=CUDA,
                ),
                got,
            )
            self._close(
                got,
                _forward_vtrace(
                    r,
                    d,
                    v,
                    nv,
                    target=target,
                    behavior=behavior,
                    cuts=cuts,
                    gamma=g,
                    trace_decay=lam,
                ),
            )
            expected = [
                [a - b for a, b in zip(x, y, strict=True)]
                for x, y in zip(got, v, strict=True)
            ]
            options = {
                "target": target,
                "behavior": behavior,
                "cuts": cuts,
                "gamma": g,
                "cuda": CUDA,
            }
            group = AdvantageBatch(r, d, v, nv, **options)
            self.assertEqual(group.shape, batch.shape)
            self._close(group.run(trace_decay=lam), expected)
            self._close(
                vtrace(r, d, v, nv, trace_decay=lam, advantages=True, **options),
                expected,
            )
            if target is None:
                self._close(
                    gae(r, d, v, nv, trace_decay=lam, gamma=g, cuts=cuts, cuda=CUDA),
                    expected,
                )
            res.append(got)
        return res

    def test_residuals_at_the_rounding_limit_and_after_freezing(self):
        m = float(1 << 54)
        r = [[1.0, -m], [1.0, -4.0], [-1.0, -m]]
        d = [[1.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
        v = [[1e16, 0.5], [1e16, 2 * m], [1e16, m]]
        nv = [[2e16, 2 * m], [2e16, 4 * m], [2e16, math.nan]]
        cuts = [[False] * 2, [True] * 2, [False] * 2]
        opts = {"gamma": 0.5, "cuda": CUDA, "cuts": cuts}
        expected = [[1.25, -1.5], [1.0, -4.0], [-1.0, -2 * m]]
        self.assertEqual(gae(r, d, v, nv, trace_decay=0.5, **opts), expected)
        batch = AdvantageBatch(r, d, v, nv, **opts)
        opts.update(
            target=[[0.25] * 2, [0.75] * 2, [0.25] * 2],
            behavior=[[0.5] * 2, [0.25] * 2, [0.5] * 2],
        )
        off = [[0.625, -0.75], [1.0, -4.0], [-0.5, -m]]
        self.assertEqual(
            vtrace(r, d, v, nv, trace_decay=0.5, advantages=True, **opts), off
        )
        for x in (r, d, v, nv, cuts):
            x[0][0] = 0
        self.assertEqual(batch.run(trace_decay=0.5), expected)
        self.assertEqual(batch.run(trace_decay=0.0)[0], [1.0, -0.5])
        self.assertEqual(batch.run(trace_decay=0.5), expected)
        if np is not None:
            view = batch.run(trace_decay=0.5, arrays=True)
            self.assertFalse(view.flags.writeable)
            np.testing.assert_array_equal(view, expected)
        with self.assertRaises(ValueError):
            batch.run(trace_decay=-1.0)

    def test_a_path_of_ordinary_search_edges(self):
        rewards = [[2.0, 1.0], [3.0, -2.0], [1.0, 4.0]]
        discounts = [[0.5, 0.0], [1.0, 0.25], [0.0, 1.0]]
        paths = TraceBatch.from_edges(rewards, discounts, cuda=CUDA)
        rewards[0][0] = discounts[1][0] = 0.0
        self.assertEqual(paths.shape, (3, 2))
        self.assertEqual(paths.run(), [[4.0, 1.0], [4.0, -1.0], [1.0, 4.0]])
        self.assertEqual(paths.run(gamma=0.5), [[2.875, 1.0], [3.5, -1.5], [1.0, 4.0]])
        self.assertEqual(paths.run(gamma=0.5), paths.run(trace_decay=0.5))
        for r, d in [
            ([], []),
            ([[1.0]], []),
            ([[1.0]], [[2.0]]),
            ([[math.inf]], [[1.0]]),
        ]:
            with self.assertRaises(ValueError):
                TraceBatch.from_edges(r, d, cuda=CUDA)

    def test_invalid_centered_parameters(self):
        x = [[1.0]]
        for fn in [AdvantageBatch, gae]:
            for g in [None, math.nan, 1.1]:
                with self.assertRaises((TypeError, ValueError)):
                    fn(x, x, x, x, gamma=g, cuda=CUDA)
        with self.assertRaises(TypeError):
            vtrace(x, x, x, x, advantages="false", cuda=CUDA)
        with self.assertRaises(ValueError):
            gae(x, x, x, [[math.nan]], cuda=CUDA)

    def test_exact_mismatched_and_special_cases(self):
        r, d = [[2.0, 2.0], [4.0, 4.0]], [[1.0, 1.0], [1.0, 0.5]]
        v, nv = [[1.0, 1.0], [3.0, 3.0]], [[7.0, 7.0], [5.0, 5.0]]  # nv[0] != v[1]
        pi, mu = [[0.9, 0.25], [0.8, 0.25]], [[0.3, 0.5], [0.8, 1.0]]
        res = self._check(
            r,
            d,
            v,
            nv,
            target=pi,
            behavior=mu,
            runs=((0.5, 0.5), (0.5, 0.0), (0.0, 1.0)),
        )
        self._close(res[0], [[6.375, 3.3203125], [6.5, 3.5625]])
        self._close(res[1], [[5.5, 3.25], [6.5, 3.5625]])
        self._close(res[2], [[2.0, 1.5], [4.0, 3.25]])  # gamma=0 still applies rho
        onp = self._check(r, d, v, nv, runs=((0.5, 0.5),))[0]
        self._close(
            onp,
            self._check(
                r,
                d,
                v,
                nv,
                target=[[1.0, 0.7], [0.6, 1.0]],
                behavior=[[0.2, 0.7], [0.1, 0.5]],
                runs=((0.5, 0.5),),
            )[0],
        )
        out = self._check(
            [[3.0, 4.0]],
            [[0.5, 0.0]],
            [[1.0, 2.0]],
            [[6.0, float("nan")]],
            target=[[0.5, 0.25]],
            behavior=[[1.0, 0.5]],
            cuts=[[True, False]],
            runs=((0.5, 1.0),),
        )[0]
        self._close(out, [[2.75, 3.0]])  # A zero discount keeps the current ratio.

    def test_tiny_behavior_clipping(self):
        eps, sub = math.nextafter(0.0, 1.0), math.ldexp(1.0, -1030)
        r, d = (
            [[1.0, 2.0, 3.0, 1.5], [-0.5, 1.5, -1.0, 2.0], [2.0, -1.0, 0.5, 4.0]],
            [[0.8, 0.9, 1.0, 0.5], [0.5, 0.8, 0.7, 0.9], [0.9, 0.0, 0.5, 1.0]],
        )
        v, nv = (
            [[0.5, 1.0, 2.0, 0.25], [1.25, 0.5, -0.5, 1.0], [0.75, 2.0, 1.5, -0.5]],
            [
                [2.0, -1.0, 0.25, 3.0],
                [0.0, 4.0, 1.0, -2.0],
                [1.5, float("nan"), 0.5, 2.5],
            ],
        )
        pi = [[1.0, eps, 0.0, eps], [0.5, sub, 0.0, 0.0], [1.0, 5e-301, 0.0, 1.0]]
        mu = [
            [eps, 2.0 * eps, eps, eps],
            [2.0 * sub, 2.0 * sub, sub, eps],
            [sub, 1e-300, 1e-300, eps],
        ]
        got = self._check(
            r, d, v, nv, target=pi, behavior=mu, runs=((0.9, 0.8), (1.0, 1.0))
        )
        eq = self._check(
            r,
            d,
            v,
            nv,
            target=[[1.0, 0.5, 0.0, 1.0], [1.0, 0.5, 0.0, 0.0], [1.0, 0.5, 0.0, 1.0]],
            behavior=[[1.0] * 4] * 3,
            runs=((0.9, 0.8), (1.0, 1.0)),
        )
        for a, b in zip(got, eq):
            self._close(a, b)
        self.assertEqual([got[0][t][2] for t in range(3)], [v[t][2] for t in range(3)])

    def test_terminals_cuts_and_window_splits(self):
        r, d = (
            [[1.0, -0.5], [2.0, 1.5], [-1.0, 0.5], [3.0, 2.5], [0.5, -1.5]],
            [[0.9, 0.8], [0.0, 0.9], [0.85, 0.8], [0.9, 0.0], [0.7, 0.95]],
        )
        v, nv = (
            [[0.2, 1.1], [0.7, -0.3], [1.4, 0.8], [-0.6, 1.2], [0.9, 0.4]],
            [
                [1.5, 0.4],
                [float("nan"), 2.0],
                [-0.2, 1.7],
                [2.2, float("inf")],
                [0.3, -0.8],
            ],
        )
        pi, mu = (
            [[0.4, 0.8], [0.2, 0.5], [0.9, 0.3], [0.6, 0.25], [0.5, 0.7]],
            [[0.8, 0.4], [0.5, 0.5], [0.3, 0.6], [0.8, 1.0], [1.0, 0.35]],
        )
        cuts = [
            [False, False],
            [False, False],
            [False, True],
            [True, False],
            [True, False],
        ]
        full = self._check(
            r, d, v, nv, target=pi, behavior=mu, cuts=cuts, runs=((0.9, 0.85),)
        )[0]
        self._close(
            full,
            self._check(
                r,
                d,
                v,
                nv,
                target=pi,
                behavior=mu,
                cuts=cuts[:-1] + [[False, True]],
                runs=((0.9, 0.85),),
            )[0],
        )
        for j, spans in enumerate((((0, 2), (2, 4), (4, 5)), ((0, 3), (3, 4), (4, 5)))):
            for a, b in spans:
                sr, sd, sv, snv, spi, smu = (
                    _col(m, j, a, b) for m in (r, d, v, nv, pi, mu)
                )
                self._close(
                    self._check(
                        sr, sd, sv, snv, target=spi, behavior=smu, runs=((0.9, 0.85),)
                    )[0],
                    _col(full, j, a, b),
                )

    def test_randomized_differential(self):
        rng, runs = (
            random.Random(20260401),
            ((1.0, 1.0), (0.95, 0.8), (0.7, 0.0), (0.0, 0.9)),
        )
        for steps, lanes in ((1, 1), (1, 5), (2, 4), (7, 3), (13, 6), (20, 7)):

            def mat(fn, lanes=lanes, steps=steps):
                return [[fn() for _ in range(lanes)] for _ in range(steps)]

            r, v = (
                mat(lambda: rng.uniform(-3.0, 3.0)),
                mat(lambda: rng.uniform(-3.0, 3.0)),
            )
            d = mat(
                lambda: (
                    0.0
                    if (u := rng.random()) < 0.2
                    else (1.0 if u < 0.5 else rng.uniform(0.1, 0.99))
                )
            )
            nv = [
                [
                    float("nan")
                    if d[t][j] == 0.0 and rng.random() < 0.5
                    else (
                        v[t + 1][j]
                        if t + 1 < steps and rng.random() < 0.25
                        else rng.uniform(-3.0, 3.0)
                    )
                    for j in range(lanes)
                ]
                for t in range(steps)
            ]
            cuts = mat(lambda: rng.random() < 0.25)
            self._check(r, d, v, nv, cuts=cuts if steps % 2 else None, runs=runs)
            mu = mat(
                lambda: (
                    math.ldexp(1.0, -1030)
                    if rng.random() < 0.05
                    else rng.uniform(0.05, 1.0)
                )
            )
            pi = mat(lambda: 0.0 if rng.random() < 0.1 else rng.uniform(0.0, 1.0))
            res = self._check(r, d, v, nv, target=pi, behavior=mu, cuts=cuts, runs=runs)
            if (steps, lanes) == (7, 3):
                for j in range(lanes):
                    sr, sd, sv, snv, spi, smu, sc = (
                        _col(m, j, 0, steps) for m in (r, d, v, nv, pi, mu, cuts)
                    )
                    self._close(
                        self._check(
                            sr,
                            sd,
                            sv,
                            snv,
                            target=spi,
                            behavior=smu,
                            cuts=sc,
                            runs=(runs[1],),
                        )[0],
                        _col(res[1], j, 0, steps),
                    )

    def test_validation_and_numpy(self):
        o, o2, z, p, nan = [[1.0]], [[1.0], [1.0]], [[0.0]], [[0.5]], [[float("nan")]]
        for exc, args, kw in (
            ((ValueError, TypeError), (o, o, o, o), {"target": p}),
            ((ValueError, TypeError), (o, o, o, o), {"behavior": p}),
            (ValueError, (o, z, o, nan), {"target": p, "behavior": z}),
            (ValueError, (o, z, o, nan), {"target": [[1.1]], "behavior": p}),
            (ValueError, (o, o, o, o), {"target": [[-0.1]], "behavior": p}),
            (ValueError, (o, o, o, o), {"target": p, "behavior": [[1.1]]}),
            (ValueError, (o, [[-0.1]], o, o), {}),
            (ValueError, (nan, o, o, o), {}),
            (ValueError, (o, o, o, nan), {}),
            (ValueError, (o, z, nan, z), {"target": p, "behavior": o}),
            (ValueError, (o2, o2, o2, o2), {"target": p, "behavior": p}),
            (ValueError, (o, o, o, [[1.0, 2.0]]), {}),
            (ValueError, (o, o, o, o), {"cuts": [[True, False]]}),
            (ValueError, ([], [], [], []), {}),
            (TypeError, (o, o, o, o), {"cuts": [[1]]}),
        ):
            with self.assertRaises(exc):
                TraceBatch.vtrace(*args, cuda=CUDA, **kw)
            with self.assertRaises((TypeError, ValueError)):
                vtrace(*args, cuda=CUDA, **kw)
        if np is not None:
            r, d, v, nv = map(
                np.array,
                (
                    [[1.0, 2.0], [-0.5, 0.5]],
                    [[0.9, 0.0], [0.8, 0.7]],
                    [[0.2, 0.4], [0.6, 0.8]],
                    [[1.1, np.nan], [0.3, 0.9]],
                ),
            )
            pi, mu = map(np.array, ([[0.3, 0.2], [0.9, 0.5]], [[0.6, 0.8], [0.3, 1.0]]))
            cuts = np.array([[True, False], [False, True]], dtype=np.bool_)
            want = _forward_vtrace(
                r,
                d,
                v,
                nv,
                target=pi,
                behavior=mu,
                cuts=cuts,
                gamma=0.9,
                trace_decay=0.7,
            )
            batch = TraceBatch.vtrace(
                r, d, v, nv, target=pi, behavior=mu, cuts=cuts, cuda=CUDA
            )
            r[:], cuts[:] = 999.0, True
            arr = batch.run(gamma=0.9, trace_decay=0.7, arrays=True)
            self.assertEqual(
                (type(arr), arr.dtype, arr.shape, arr.flags.writeable),
                (np.ndarray, np.float64, (2, 2), False),
            )
            self._close(arr.tolist(), want)


if __name__ == "__main__":
    unittest.main()
