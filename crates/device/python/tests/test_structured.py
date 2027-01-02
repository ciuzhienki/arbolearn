"""Match a cyclic two-player game with a chance node across state layouts."""

import unittest
from collections import namedtuple

from arbolearn_native import (
    ArrayExpansion,
    ArrayPrediction,
    ArrayResult,
    ArrayTransition,
    Recurrent,
)

try:
    import numpy as np
except ImportError:
    np = None

Head = namedtuple("Head", ("flag", "tag"))


@unittest.skipIf(np is None, "NumPy is not installed")
class StructuredColumnsDifferentialTest(unittest.TestCase):
    def test_structured_matches_single_array_and_cache_identity(self):
        base = np.uint64(1 << 63)
        flag = np.array([[False], [True], [False], [False], [True]], np.bool_)
        tag_rev = np.array([[-1, 1], [-1, 1], [2, 1], [-1, 1], [0, 0]], np.int16)
        ids = base + np.array([[0], [0], [0], [1], [2]], np.uint64)
        feat = np.array(
            [
                [[0.5, -0.25]],
                [[0.5, -0.25]],
                [[-0.5, 0.75]],
                [[0.5, -0.25]],
                [[0.0, 0.0]],
            ],
            np.float32,
        )
        single = base + np.arange(5, dtype=np.uint64)[:, None]
        for a in (flag, tag_rev, ids, feat, single):
            a.setflags(write=False)
        self.assertEqual(set(ids.astype(np.float64).ravel()), {float(base)})
        player, chance = (
            np.array([0, 1, 0, 0, 0], np.int32),
            np.array([False, False, False, True, False]),
        )
        value = np.array(
            [[0.5, 0.5], [0.25, 0.75], [0.75, 0.25], [0.5, 0.5], [0.0, 0.0]]
        )
        legal, child = (
            np.array([[True, True]] * 4 + [[False, False]]),
            np.array([[3, 4], [2, 4], [0, 4], [1, 4], [4, 4]]),
        )
        priors = np.array(
            [[0.75, 0.25], [0.625, 0.375], [0.625, 0.375], [0.75, 0.25], [0.0, 0.0]]
        )
        reward = np.array(
            [
                [[0.5, 0.25], [-0.25, 0.0]],
                [[0.25, 0.5], [0.0, -0.25]],
                [[0.375, 0.125], [-0.125, 0.125]],
                [[0.125, 0.375], [0.0, -0.125]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        )

        def at(st, s):
            return ArrayPrediction(
                st, player[s], value[s], legal[s], priors[s], chance[s]
            )

        def pack(s, *, reverse=False):
            head = Head(flag[s], tag_rev[s][:, ::-1])
            rest = (ids[s], [feat[s]])
            # Deliberately permute child keys. Only the initial layout sets the order.
            return (
                {"rest": rest, "head": head}
                if reverse
                else {"head": head, "rest": rest}
            )

        roots, opts = (
            [0, 1, 2, 1, 0],
            {"budget": 64, "row_budgets": [0, 1, 8, 24, 64], "row_seeds": range(5)},
        )
        self.assertEqual(
            ArrayResult._fields,
            ("action", "visits", "value", "improved", "policy_value", "qvalues"),
        )
        for cache in (False, True):
            got_edges, ref_edges = [], []

            def expand_struct(q, got_edges=got_edges):
                self.assertIsInstance(q, ArrayExpansion)
                self.assertIs(type(q.state), dict)
                self.assertEqual(list(q.state), ["head", "rest"])
                h, (i, [w]) = q.state["head"], q.state["rest"]
                self.assertIs(type(h), Head)
                self.assertIs(type(q.state["rest"]), tuple)
                self.assertIs(type(q.state["rest"][1]), list)
                s = (
                    h.flag[:, 0].astype(np.intp)
                    + 2 * (h.tag[:, 1] == 2)
                    + 3 * (i[:, 0] - base).astype(np.intp)
                )
                for a, b in zip(
                    (h.flag, h.tag, i, w),
                    (flag[s], tag_rev[s][:, ::-1], ids[s], feat[s]),
                    strict=True,
                ):
                    self.assertTrue(a.dtype == b.dtype and not a.flags.writeable)
                    np.testing.assert_array_equal(a, b)
                self.assertFalse(
                    any(a.flags.writeable for a in (q.action, q.row, q.visit))
                )
                got_edges.extend(
                    zip(q.row.tolist(), s.tolist(), q.action.tolist(), strict=True)
                )
                c = child[s, q.action]
                return ArrayTransition(
                    at(pack(c, reverse=True), c),
                    reward[s, q.action],
                    np.full(len(s), 0.5),
                )

            def expand_single(q, ref_edges=ref_edges):
                s = (q.state[:, 0] - base).astype(np.intp)
                ref_edges.extend(
                    zip(q.row.tolist(), s.tolist(), q.action.tolist(), strict=True)
                )
                c = child[s, q.action]
                return ArrayTransition(
                    at(single[c], c), reward[s, q.action], np.full(len(s), 0.5)
                )

            m_got = Recurrent.from_columns(
                at(pack(slice(3)), slice(3)),
                expand_struct,
                chance=True,
                cache=cache,
                structured=True,
            )
            m_ref = Recurrent.from_columns(
                at(single[:3], slice(3)), expand_single, chance=True, cache=cache
            )
            got, ref = (
                m_got.search(roots, arrays=True, **opts),
                m_ref.search(roots, arrays=True, **opts),
            )
            self.assertEqual(got_edges, ref_edges)
            self.assertEqual({s for _, s, _ in got_edges}, {0, 1, 2, 3})
            if cache:
                self.assertEqual(len(got_edges), len({(s, a) for _, s, a in got_edges}))
            else:
                self.assertGreater(len(got_edges), len(set(got_edges)))
            for f in ArrayResult._fields:
                a, b = getattr(got, f), getattr(ref, f)
                self.assertTrue(a.dtype == b.dtype and not a.flags.writeable)
                np.testing.assert_array_equal(a, b, err_msg=f"{cache=} {f}")
            self.assertEqual(m_got.search(roots, **opts), m_ref.search(roots, **opts))
            self.assertEqual(got_edges, ref_edges)

    def test_signed_zero_cache_keys_and_duplicate_roots(self):
        seen = []

        def prediction(x, live):
            return ArrayPrediction(
                {"x": x, "unit": None},
                np.zeros(len(x), np.int32),
                np.zeros((len(x), 1)),
                np.full((len(x), 1), live),
                np.ones((len(x), 1)),
            )

        def expand(q):
            x = q.state["x"]
            seen.extend(np.signbit(x).tolist())
            return ArrayTransition(
                prediction(x, False), np.copysign(1.0, x)[:, None], np.zeros(len(x))
            )

        model = Recurrent.from_columns(
            prediction(np.array([-0.0, 0.0]), True), expand, cache=True, structured=True
        )
        result = model.search([0, 1, 0, 1], budget=2, search_single_action=True)
        self.assertCountEqual(seen, [True, False])
        self.assertEqual(result.qvalues, [[[-1.0]], [[1.0]]] * 2)
