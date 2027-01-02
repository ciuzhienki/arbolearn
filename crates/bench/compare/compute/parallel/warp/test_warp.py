"""Synthetic controls for the timing gate and observation reader."""

import unittest
from collections import Counter
from math import comb
from types import SimpleNamespace

import panels as p
import results as r


def example():
    seed = 0x75001234
    game = p.reference.Game(4, seed)
    state, key = next(p.reference.starts(seed, len(game.pairs)))
    requests = r.Requests(game)
    levels = Counter()
    result, _, _ = p.reference.recursive(
        requests, (0, *game.pairs[state]), key, 32, levels, True
    )
    policy = result["policy"]
    pick = policy.index(max(policy))

    def vector(v):
        return ",".join(map(str, v))

    lines = [
        [
            "setup",
            "test",
            4,
            32,
            1,
            seed,
            "local",
            5,
            len(requests.seen),
            vector(levels[d] for d in range(6)),
        ],
        [
            "row",
            "test",
            0,
            state,
            key,
            vector(game.q[state]),
            pick,
            vector(result["counts"]),
            vector(policy),
            result["value"],
        ],
        ["layout", "test", 1073836, 50],
        *(["check", "test", method, 0, 0, 0, 0, 0, pick] for method in ("g", "s", "a")),
    ]
    rng = p.reference.words(key + 0xE834B2EE00000000 + (32 << 44) + (1 << 32))
    order = list(range(6))
    for g in range(2):
        for i in (5, 4, 3, 2, 1):
            j = p.reference.index(rng, i + 1)
            order[i], order[j] = order[j], order[i]
        for turn in range(2):
            for pos, method in enumerate(order):
                lines.append(
                    ["clock", "test", g, turn, pos, method, 1 + method + 100 * g]
                )
            order.reverse()
    return {"test": (4, 32, 1, seed, "local")}, lines


class Warp(unittest.TestCase):
    def test_design(self):
        keys = {"a": "01" * 32, "b": "02" * 32}
        cases = p.derive(keys)
        self.assertEqual(len(cases), 36)
        self.assertEqual(len({v[3] for v in cases.values()}), 4)
        self.assertEqual(sum(v[2] for v in cases.values()), 13068)
        self.assertEqual(len(set(p.profiles(keys))), 22)
        for name, (w, b, n, seed, kind) in cases.items():
            self.assertEqual(seed >> 24, 0x75)
            if kind == "net":
                self.assertEqual(cases[p.name(name[0], w, b, n, "local")][3], seed)
        with self.assertRaises(ValueError):
            p.derive(dict.fromkeys(p.PANELS, "01" * 32))
        comparisons = sum(len(r.contrasts(w)) for w, _ in p.TASKS) * 6
        self.assertEqual(comparisons, 78)
        single = sum(comb(16, k) for k in (15, 16)) / 2**16
        self.assertEqual(single, 17 / 65536)
        self.assertLess(comparisons * 2 * single, 0.04047)
        self.assertEqual(set(r.contrasts(4)), {("s", "g"), ("a", "g"), ("a", "s")})
        self.assertEqual(
            set(r.contrasts(32)), set(r.contrasts(4)) | {("w", "g"), ("w", "s")}
        )

    @staticmethod
    def panel(**methods):
        return SimpleNamespace(
            pairs={
                (scope, method): values if isinstance(values, list) else [values] * 16
                for scope in r.SCOPES
                for method, values in methods.items()
            },
            roots=[SimpleNamespace(action=0, q=[1, 1])],
            actions={k: [0] for k in methods},
            errors={k: (0,) * 4 for k in methods},
        )

    @staticmethod
    def stats(pair, method, reference, scope="full"):
        fields = r.FORMAT["paired"].split()[4:]
        return dict(zip(fields, r.primary(pair, scope, method, reference), strict=True))

    def test_panel_gate_and_original_agreement(self):
        a = self.panel(a=[94] * 15 + [95], s=100, g=100)
        b = self.panel(a=[102] + [94] * 15, s=100, g=100)
        self.assertEqual(self.stats([a, b], "a", "g")["full_vs_g_pass"], 1)
        self.assertEqual(self.stats([a, b], "a", "s")["contrast_pass"], 1)
        b.actions["g"] = [1]
        self.assertEqual(self.stats([a, b], "a", "s")["contrast_pass"], 0)
        b.actions["g"] = [0]
        a.roots[0].action = 1
        self.assertEqual(self.stats([a, b], "a", "s")["contrast_pass"], 0)
        with self.assertRaises(ValueError):
            r.gate([1] * 15, [1] * 17)

    def test_pooled_interval_can_hide_a_weak_panel(self):
        strong = self.panel(s=50, g=100)
        weak = self.panel(s=[94] * 10 + [110] * 6, g=100)
        for pair in ([strong, weak], [weak, strong]):
            obs = self.stats(pair, "s", "g")
            self.assertLess(max(obs["median_a"], obs["median_b"]), 1)
            self.assertEqual(obs["hi"], 0.94)
            self.assertEqual(max(obs["ord15_a"], obs["ord15_b"]), 1.1)
            self.assertEqual(obs["contrast_pass"], 0)
            self.assertEqual(obs["full_vs_g_pass"], 0)
        boundary = self.panel(s=[94] * 14 + [95] * 2, g=100)
        obs = self.stats([strong, boundary], "s", "g")
        self.assertEqual(obs["ord15_b"], 0.95)
        self.assertEqual(obs["contrast_pass"], 0)

    def test_local_speedup_does_not_offset_staging_cost(self):
        a = self.panel(g=100, s=120, w=110, a=90)
        b = self.panel(g=100, s=120, w=110, a=90)
        local = self.stats([a, b], "w", "s")
        self.assertEqual(local["contrast_pass"], 1)
        self.assertEqual(local["full_vs_g_pass"], "NA")
        self.assertEqual(self.stats([a, b], "s", "g")["full_vs_g_pass"], 0)
        self.assertEqual(self.stats([a, b], "w", "g")["full_vs_g_pass"], 0)
        self.assertEqual(self.stats([a, b], "a", "g")["full_vs_g_pass"], 1)
        for panel in (a, b):
            panel.pairs["finish", "w"] = [80] * 16
        finish = self.stats([a, b], "w", "g", "finish")
        self.assertEqual(finish["contrast_pass"], 1)
        self.assertEqual(finish["full_vs_g_pass"], "NA")

    def test_replay_and_corruption(self):
        cases, rows = example()

        def decode():
            data = "\n".join(" ".join(map(str, row)) for row in rows).encode()
            return r.decode(data, cases, 1)

        run = decode()["test"]
        self.assertEqual(run.pairs["finish", "a"], [212])
        r.replay({"test": run})
        for line, column, value in [
            (1, 2, 1),
            (1, 3, 3000),
            (1, 9, "nan"),
            (2, 2, 6),
            (3, 3, "1e-15"),
            (4, 4, "nan"),
            (5, 6, "1e-7"),
            (5, 7, 1),
            (6, 5, 8),
            (16, 6, 0),
        ]:
            with self.subTest(line=line, column=column), self.assertRaises(ValueError):
                old = rows[line][column]
                rows[line][column] = value
                try:
                    decode()
                finally:
                    rows[line][column] = old
        run.roots[0].q[0] += 1
        with self.assertRaisesRegex(ValueError, "integer DP"):
            r.replay({"test": run})

    def test_payload_and_profiles(self):
        self.assertEqual(r.payload(32, 128, 1024, "net"), 14251936)
        self.assertEqual(r.payload(32, 32, 1, "local"), 4294604)
        self.assertEqual(r.payload(4, 128, 64, "local"), 1373644)
        run = SimpleNamespace(
            params=(4, 128, 1, 0, "local"), setup=["ok"], actions={"s": [1]}
        )
        record = {
            "result": "setup test ok\nprofile test s 1\nload test s 200 200000000 2800000000 2600000000",
            "samples": [[100000000 * i, "42, 12, 15, 1234"] for i in range(32)],
            "wall_ns": 2900000000,
        }
        profile = r.telemetry(record, "test", "s", run)
        self.assertEqual(profile[8:10], (27, 17))
        self.assertEqual(profile[-1], 100)
        record["samples"][10][0] = record["samples"][9][0]
        with self.assertRaisesRegex(ValueError, "buffered"):
            r.telemetry(record, "test", "s", run)


if __name__ == "__main__":
    unittest.main()
