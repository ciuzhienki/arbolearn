"""Check frozen actor and critic inference with lists alone."""

import unittest

from arbolearn_native import Mlp, Prediction


def weights():
    # h = relu(x). The second move has a much higher logit than the first.
    return {
        "inputs": 1,
        "hidden": 1,
        "outputs": 4,
        "data": [1.0, 0.0, 1.0, 1000.0, -1.0, 2.0, 0.0, 0.0, 0.0, 3.0],
    }


class FrozenHead(unittest.TestCase):
    def test_preserves_states_and_masks_before_the_softmax(self):
        data = weights()
        net = Mlp(data, actions=2, players=2)
        data["data"].clear()
        first = object()
        batch = [
            (first, 1, [2.0], [True, False]),
            (None, 0, [-1.0], [True, True]),
            ({"key": 3}, 1, [3.0], [True, True]),
        ]
        out = net.predict(iter(batch))
        self.assertIs(out[0].state, first)
        self.assertEqual(out[0], Prediction(first, 1, [-2.0, 7.0], [1.0, None]))
        self.assertEqual(out[1], Prediction(None, 0, [0.0, 3.0], [1.0, 1.0]))
        self.assertEqual(out[2], Prediction({"key": 3}, 1, [-3.0, 9.0], [0.0, 1.0]))
        self.assertEqual(net.predict([]), [])
        self.assertEqual(out, net.predict(batch))

    def test_rejects_wrong_head_sizes_and_malformed_decisions(self):
        for updates in [
            {"data": [1.0]},
            {"hidden": 0},
            {"inputs": 10},
            {"outputs": 5},
            {"data": [float("nan")] * 10},
        ]:
            with self.assertRaises(ValueError):
                Mlp({**weights(), **updates}, actions=2, players=2)
        with self.assertRaises(ValueError):
            Mlp(weights(), actions=0, players=4)
        net = Mlp(weights(), actions=2, players=2)
        live = ("s", 0, [1.0], [True, True])
        for player, features, legal in [
            (2, [1.0], [True, False]),
            (-1, [1.0], [True, False]),
            (0, [1.0], [True]),
            (0, [1.0], [False, False]),
            (0, [1.0, 1.0], [True, False]),
            (0, [float("inf")], [True, False]),
            (0, [1e308], [True, False]),
        ]:
            with self.assertRaises(ValueError):
                net.predict([live, (None, player, features, legal)])
        with self.assertRaises(TypeError):
            net.predict([(None, 0, [1.0], [0, 1])])
        self.assertEqual(net.predict([live])[0].value, [-1.0, 5.0])
