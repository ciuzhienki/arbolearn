# usage: python3 -BS test_alias.py
"""Offline examples for ambiguous mappings, teacher quality, and paired decisions."""

import unittest
from itertools import product

from common import CASES, GRID
from compare import Observation, interval, selection, summaries, upper
from independent import END, LOOKUP, check, history, signature
from plans import (
    TEMPLATE,
    encode,
    generate,
    policy,
    prepare,
    project,
    route_maps,
    rows,
    value_query,
)


def mini(seed, blind):
    scenes, labs = generate(seed, blind)
    data = scenes, labs, prepare(scenes)
    fit = history(seed)[0][-2]
    choices = {(src, method): 2 for src, method, _ in GRID} if blind else None
    return choices, list(rows(seed, data, fit, choices))


class Transfer(unittest.TestCase):
    def test_all_partitions(self):
        count = 0
        for sensor, inverses in LOOKUP.items():
            expected = {tuple(g.index(i) for i in range(8)) for g in inverses}
            observed = list(route_maps(TEMPLATE, sensor))
            self.assertEqual(set(observed), expected)
            self.assertEqual(len(observed), len(inverses))
            count += len(observed)
        self.assertEqual(count, 128 * 21)

    def test_unique_skills_with_ambiguous_actions(self):
        for first, second, rewards in (("B", "D", {17, 132}), ("C", "E", {17})):
            sensor = signature(END.replace(first, second))
            maps, assignments = project(sensor, {"hits": {0, 4}})
            self.assertEqual(len(maps), 2)
            self.assertEqual(set(assignments["hits"]), rewards)

    def test_one_observation(self):
        for left, right in ((17, 132), (17, 129), (3, 5)):
            candidates = [left, right]
            j = value_query(candidates)
            self.assertEqual((left ^ right) >> j & 1, 1)
            for actual in candidates:
                for mode in ("value", "joint"):
                    visited = []

                    def read(index, log=visited, paid=actual):
                        log.append(index)
                        return (paid >> index) & 1

                    result = policy(candidates, candidates, mode, 2, read)
                    self.assertEqual(visited, [result[0]])
                    self.assertEqual(encode(actual, result)[9:11], "26")

    def test_no_additional_probe_on_fallback(self):
        visits = []

        def miss(index):
            visits.append(index)
            return 0

        query, scores, fallback = policy([17], [17, 132], "zero", 0, miss)
        self.assertTrue(fallback)
        self.assertEqual(visits, [query])
        self.assertEqual(scores, [0, 0, 1, 0, 0, 0, 0, 1])

    def test_replay_and_selection(self):
        data = {"develop": [], "validate": [], "a": [], "b": []}
        for blind, seed in product((False, True), (903, 904)):
            chosen, stored = mini(seed, blind)
            panel = "a" if blind else "develop"
            decoded = list(check(panel, seed, 1, iter(stored), chosen))
            observations = [Observation(r, chosen) for r in decoded]
            self.assertEqual(len(observations), len(CASES) if blind else 1)
            data[panel].extend(observations)
            for bad in (stored[1:], stored + stored, ["a" + stored[0], *stored[1:]]):
                with self.assertRaises(ValueError):
                    list(check(panel, seed, 1, iter(bad), chosen))
        data["validate"] = data["develop"]
        chosen, _ = selection(data["develop"], data["validate"])
        self.assertEqual(len(chosen), 10)
        # Repeat the two deterministic examples only to exercise the report shape.
        data["a"] = data["b"] = (data["a"][4:] + data["a"][:4]) * 192
        tables = summaries(data)
        self.assertEqual(len(tables["contrasts.tsv"].splitlines()), 35)
        self.assertEqual(len(tables["risks.tsv"].splitlines()), 33)
        self.assertEqual(tables["decisions.tsv"].splitlines()[1], "0\t0")

    def test_cutoffs(self):
        self.assertLess(upper(6), 0.05)
        self.assertGreater(upper(7), 0.05)
        self.assertEqual(upper(384), 1.0)
        self.assertEqual(interval([2] * 768)[-1], 0)
        self.assertEqual(interval([0] * 384 + [2] * 384)[-1], 0)
        self.assertEqual(interval([1, 1, 2, 2] * 192)[-1], 1)


if __name__ == "__main__":
    unittest.main()
