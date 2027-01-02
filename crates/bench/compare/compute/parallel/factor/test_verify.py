"""Audit the cross-check itself without a compiler or archive."""

import unittest
from copy import deepcopy

import fixtures
import reference
import verify


class Reader(unittest.TestCase):
    def setUp(self):
        self.graph = fixtures.menu([1, 0], [1, 1]).graph
        self.result = reference.solve(self.graph, "max")

    def test_all_rules_on_leaf(self):
        text = "".join(rule + "\n3\n\n\n-1\n-1\n" for rule in verify.RULES)
        graph = {
            "levels": [0, 1],
            "states": [(3, 1, 1, 0)],
            "actions": [],
            "outcomes": [],
        }
        for rule, result in verify.decode(text).items():
            verify.validate(graph, rule, result)
        for s in (text + "\n", text.replace("prior", "max"), text[:-4]):
            with self.assertRaises(ValueError):
                verify.decode(s)

    def test_rejects_invalid_replies(self):
        for key, row in (
            ("values", [float("nan"), 0]),
            ("q", [1, float("inf")]),
            ("q", [0, 0, 0]),
            ("policy", [0.9, 0.1]),
            ("policy", [2, -1]),
            ("best", [1, -1]),
            ("mode", [0, 0]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.validate(self.graph, "max", {**self.result, key: row})
        with self.assertRaises(ValueError):
            verify.validate(self.graph, "reverse", self.result)

    def test_substitution(self):
        for key in ("values", "q"):
            wrong = deepcopy(self.result)
            wrong[key][0] += 1e-10
            with self.assertRaises(ValueError):
                verify.Report().compare("case", self.graph, "max", wrong, self.result)

    def test_models_and_controls(self):
        graphs = dict(fixtures.graphs())
        self.assertEqual(len(graphs), 20)
        data = {
            name: {rule: reference.solve(graph, rule) for rule in verify.RULES}
            for name, graph in graphs.items()
            if name
            in ("paths", "pooled", "exact", "memory", "lanes", "credits", "complete")
        }
        verify.root_assertions(data)
        data["pooled"]["max"] = data["paths"]["max"]
        with self.assertRaises(ValueError):
            verify.root_assertions(data)


if __name__ == "__main__":
    unittest.main()
