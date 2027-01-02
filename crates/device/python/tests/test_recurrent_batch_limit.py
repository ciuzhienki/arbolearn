"""Constructor batch_limit checks for Recurrent and Recurrent.from_columns."""

import unittest

from arbolearn_native import (
    ArrayPrediction,
    ArrayTransition,
    Prediction,
    Recurrent,
    Transition,
)

try:
    import numpy as np
except ImportError:
    np = None


def _opaque_start(state_id):
    return Prediction(state_id, 0, [0.0], [1.0, 1.0])


def _opaque_terminal(reward):
    return Transition(Prediction(None, 0, [0.0], [None, None]), [reward], 0.0)


def _opaque_recorder(batches):
    def expand(requests):
        batches.append([(q.state, q.action, q.row, q.visit) for q in requests])
        return [_opaque_terminal(float(q.state * 10 + q.action)) for q in requests]

    return expand


def _flatten(batches):
    return [item for batch in batches for item in batch]


def _array_prediction(states):
    n = len(states)
    return ArrayPrediction(
        np.asarray(states, dtype=np.int64),
        np.zeros(n, dtype=np.int32),
        np.zeros((n, 1), dtype=np.float64),
        np.ones((n, 2), dtype=bool),
        np.ones((n, 2), dtype=np.float64),
    )


def _array_terminal(n):
    return ArrayPrediction(
        np.zeros(n, dtype=np.int64),
        np.zeros(n, dtype=np.int32),
        np.zeros((n, 1), dtype=np.float64),
        np.zeros((n, 2), dtype=bool),
        np.zeros((n, 2), dtype=np.float64),
    )


def _array_recorder(batches):
    def expand(requests):
        states = requests.state.tolist()
        actions = requests.action.tolist()
        rows = requests.row.tolist()
        visits = requests.visit.tolist()
        batches.append(list(zip(states, actions, rows, visits, strict=True)))
        n = len(states)
        reward = np.asarray(
            [[float(s * 10 + a)] for s, a in zip(states, actions, strict=True)],
            dtype=np.float64,
        )
        return ArrayTransition(
            _array_terminal(n),
            reward,
            np.zeros(n, dtype=np.float64),
        )

    return expand


class BatchLimitValidation(unittest.TestCase):
    def test_invalid_limits_rejected(self):
        starts = [_opaque_start(0)]
        expand = _opaque_recorder([])
        for bad in (0, -1, -100):
            with self.assertRaises(ValueError):
                Recurrent(starts, expand, batch_limit=bad)
            with self.assertRaises(ValueError):
                Recurrent.from_columns(None, expand, batch_limit=bad)
        for bad in (True, False, 1.5, "2"):
            with self.assertRaises(TypeError):
                Recurrent(starts, expand, batch_limit=bad)
            with self.assertRaises(TypeError):
                Recurrent.from_columns(None, expand, batch_limit=bad)

    def test_batch_limit_is_keyword_only(self):
        starts = [_opaque_start(0)]
        expand = _opaque_recorder([])
        with self.assertRaises(TypeError):
            Recurrent(starts, expand, False, None, 1, 2)
        with self.assertRaises(TypeError):
            Recurrent.from_columns(None, expand, False, False, 1, False, 2)


class OpaqueBatchLimit(unittest.TestCase):
    def test_tail_chunk_row_visit_and_search_variants(self):
        starts = [_opaque_start(i) for i in range(5)]
        ref_batches = []
        lim_batches = []
        ref = Recurrent(starts, _opaque_recorder(ref_batches))
        lim = Recurrent(starts, _opaque_recorder(lim_batches), batch_limit=2)

        indices = [0, 1, 2, 3, 4]
        ref_result = ref.search(indices, budget=2, seed=0)
        lim_result = lim.search(indices, budget=2, seed=0)
        self.assertEqual(lim_result, ref_result)

        self.assertTrue(all(1 <= len(b) <= 2 for b in lim_batches))
        visit0_sizes = [len(b) for b in lim_batches if b[0][3] == 0]
        self.assertEqual(visit0_sizes, [2, 2, 1])
        self.assertEqual(_flatten(lim_batches), _flatten(ref_batches))
        visit0_rows = [item[2] for item in _flatten(lim_batches) if item[3] == 0]
        self.assertEqual(visit0_rows, [0, 1, 2, 3, 4])

        self.assertEqual(
            lim.search(indices, budget=2, seed=0, actions_only=True),
            ref.search(indices, budget=2, seed=0, actions_only=True),
        )
        self.assertEqual(
            lim.search(indices, budget=2, seed=0, retain_tree=True).result(),
            ref.search(indices, budget=2, seed=0, retain_tree=True).result(),
        )
        ref_roots = ref.search(indices, budget=2, seed=0, targets_for=0)
        lim_roots = lim.search(indices, budget=2, seed=0, targets_for=0)
        self.assertEqual(lim_roots.values(), ref_roots.values())

    def test_cache_dedup_before_chunking(self):
        starts = [_opaque_start(s) for s in (0, 1, 0, 2, 1)]
        ref_batches = []
        lim_batches = []
        ref = Recurrent(starts, _opaque_recorder(ref_batches), key=int)
        lim = Recurrent(starts, _opaque_recorder(lim_batches), key=int, batch_limit=2)

        indices = [0, 1, 2, 3, 4]
        self.assertEqual(
            lim.search(indices, budget=1, seed=0),
            ref.search(indices, budget=1, seed=0),
        )
        self.assertEqual([len(b) for b in lim_batches], [2, 1])
        self.assertEqual(_flatten(lim_batches), _flatten(ref_batches))
        self.assertEqual([item[2] for item in _flatten(lim_batches)], [0, 1, 3])
        self.assertTrue(all(item[3] == 0 for item in _flatten(lim_batches)))

    def test_materialize_uses_smaller_limit(self):
        starts = [_opaque_start(i) for i in range(5)]

        small_ctor_batches = []
        small_ctor = Recurrent(
            starts, _opaque_recorder(small_ctor_batches), key=int, batch_limit=2
        )
        small_ctor.materialize(20, batch_limit=5)
        self.assertTrue(small_ctor_batches)
        self.assertTrue(all(1 <= len(b) <= 2 for b in small_ctor_batches))

        small_call_batches = []
        small_call = Recurrent(
            starts, _opaque_recorder(small_call_batches), key=int, batch_limit=5
        )
        small_call.materialize(20, batch_limit=2)
        self.assertTrue(small_call_batches)
        self.assertTrue(all(1 <= len(b) <= 2 for b in small_call_batches))


@unittest.skipIf(np is None, "NumPy is not installed")
class ColumnsBatchLimit(unittest.TestCase):
    def test_tail_chunk_row_visit_and_equivalence(self):
        starts = _array_prediction([0, 1, 2, 3, 4])
        ref_batches = []
        lim_batches = []
        ref = Recurrent.from_columns(starts, _array_recorder(ref_batches))
        lim = Recurrent.from_columns(
            starts, _array_recorder(lim_batches), batch_limit=2
        )

        indices = [0, 1, 2, 3, 4]
        self.assertEqual(
            lim.search(indices, budget=2, seed=0),
            ref.search(indices, budget=2, seed=0),
        )
        self.assertTrue(all(1 <= len(b) <= 2 for b in lim_batches))
        visit0_sizes = [len(b) for b in lim_batches if b[0][3] == 0]
        self.assertEqual(visit0_sizes, [2, 2, 1])
        self.assertEqual(_flatten(lim_batches), _flatten(ref_batches))
        visit0_rows = [item[2] for item in _flatten(lim_batches) if item[3] == 0]
        self.assertEqual(visit0_rows, [0, 1, 2, 3, 4])

    def test_cache_dedup_before_chunking_and_materialize(self):
        starts = _array_prediction([0, 1, 0, 2, 1])
        ref_batches = []
        lim_batches = []
        ref = Recurrent.from_columns(starts, _array_recorder(ref_batches), cache=True)
        lim = Recurrent.from_columns(
            starts, _array_recorder(lim_batches), cache=True, batch_limit=2
        )

        indices = [0, 1, 2, 3, 4]
        self.assertEqual(
            lim.search(indices, budget=1, seed=0),
            ref.search(indices, budget=1, seed=0),
        )
        self.assertEqual([len(b) for b in lim_batches], [2, 1])
        self.assertEqual(_flatten(lim_batches), _flatten(ref_batches))
        self.assertEqual([item[2] for item in _flatten(lim_batches)], [0, 1, 3])
        self.assertTrue(all(item[3] == 0 for item in _flatten(lim_batches)))

        mat_batches = []
        mat_model = Recurrent.from_columns(
            starts, _array_recorder(mat_batches), cache=True, batch_limit=2
        )
        mat_model.materialize(20, batch_limit=5)
        self.assertTrue(mat_batches)
        self.assertTrue(all(1 <= len(b) <= 2 for b in mat_batches))
