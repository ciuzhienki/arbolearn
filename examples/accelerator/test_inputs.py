"""Keep model integration errors local to the input that changed."""

import unittest

import jax
import jax.numpy as jnp
from arbolearn_jax import Prediction, search
from take_away import play, predict


class InputsTest(unittest.TestCase):
    def setUp(self):
        self.root = predict(jnp.array([2, 4], jnp.int32), jnp.zeros(2, jnp.int32))
        self.key = jax.random.key(0)

    def test_reject_malformed_inputs_before_allocation(self):
        root = self.root
        for message, change in [
            ("legal", {"legal": root.legal[:, 0]}),
            ("player", {"player": None}),
            ("state", {"state": (root.state, jnp.array(0))}),
            ("priors", {"priors": root.priors.astype(jnp.complex64)}),
            ("value", {"value": root.value.astype(jnp.complex64)}),
        ]:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex((TypeError, ValueError), message),
            ):
                search(root._replace(**change), None, self.key, play, budget=0)

    def test_logit_layout(self):
        root = self.root
        for message, legal, logits in [
            ("boolean", root.priors, root.priors),
            ("legal", root.legal[:, :0], root.priors[:, :0]),
            ("same shape", root.legal, root.priors[:, 0]),
            ("logits", root.legal, root.priors.astype(jnp.complex64)),
        ]:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex((TypeError, ValueError), message),
            ):
                Prediction.from_logits(
                    root.state, root.player, root.value, legal, logits
                )

    def check_step(self, message, **updates):
        def recurrent(*args):
            return play(*args)._replace(**updates)

        with (
            self.subTest(message=message),
            self.assertRaisesRegex((TypeError, ValueError), message),
        ):
            search(self.root, None, self.key, recurrent, budget=2)

    def test_report_incompatible_model_layouts_during_tracing(self):
        root = self.root
        self.check_step("child legal", child=predict(*root.state, moves=3))
        self.check_step("child value", child=root._replace(value=root.value[:, :1]))
        other_player = root.player.astype(jnp.uint8)
        self.check_step("child player", child=root._replace(player=other_player))
        self.check_step("structure", child=root._replace(state={"board": root.state}))
        for state in [(root.player[:, None], root.player), (root.player, other_player)]:
            self.check_step("state leaf", child=root._replace(state=state))
        self.check_step("reward", reward=root.value[:, 0])
        self.check_step("discount", discount=jnp.ones((2, 1)))
        self.check_step("reward", reward=root.value.astype(jnp.complex64))
        self.check_step("discount", discount=root.player.astype(jnp.complex64))


if __name__ == "__main__":
    unittest.main()
