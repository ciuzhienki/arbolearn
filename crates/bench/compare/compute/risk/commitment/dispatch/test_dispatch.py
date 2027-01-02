"""Check the dispatcher on synthetic cases without measurements."""

import hashlib
import itertools
import lzma
import tempfile
import unittest
from pathlib import Path

from dispatch import command, compile_runs, continuation, evaluate, observations
from renewal import renewal


class Dispatch(unittest.TestCase):
    def test_compiled_actions(self):
        for prefix in itertools.product("0123", repeat=5):
            policy = "".join(prefix) + "1" * 13
            plan = compile_runs(policy)
            self.assertEqual(len(plan), len(policy))
            for i, encoded in enumerate(plan):
                self.assertEqual(command(encoded), int(policy[i]))
                for step in (-1, 0, 1, 2):
                    target = i + step
                    if not 0 <= target < len(plan):
                        continue
                    hit = continuation(encoded, i, target)
                    if policy[i] == "3":
                        self.assertEqual(hit, 3)
                    elif (policy[i] in "02" and step == 0) or (
                        policy[i] == "1" and step == 1 and policy[target] in "13"
                    ):
                        self.assertEqual(hit, plan[target])
                    else:
                        self.assertIsNone(hit)

    def test_mismatch_releases_before_skill(self):
        code = compile_runs("113" + "0" * 15)[0]
        self.assertEqual(command(code), 1)
        self.assertIsNone(continuation(code, 0, 0))
        self.assertIsNone(continuation(code, 0, 2))
        code = continuation(code, 0, 1)
        self.assertEqual(command(code), 1)
        self.assertEqual(continuation(code, 1, 2), 3)

    def test_unexpected_path_changes_the_next_command(self):
        for end in itertools.product("0123", repeat=3):
            policy = "1" * 15 + "".join(end)
            plan = compile_runs(policy)
            # An unexpected jump, a pause, a backward move, and the final positions.
            route = (0, 1, 2, 15, 15, 16, 14, 15, 16, 17)
            saved = None
            active = False
            for state, successor in itertools.pairwise(route):
                value = plan[state] if saved is None else saved
                action = command(value)
                self.assertEqual(action, 3 if active else int(policy[state]))
                saved = continuation(value, state, successor)
                active = action == 3
            self.assertEqual(
                command(saved if saved is not None else plan[17]),
                3 if active else int(policy[17]),
            )

    def test_goals_and_commitment(self):
        fast = evaluate("1" * 18, 0)
        self.assertEqual(fast, (-18, 1, 18, 18, 1, 0, 17, 0))
        self.assertEqual(evaluate("3" * 18, 0), (-18, 1, 1, 1, 1, 0, 0, 17))
        self.assertEqual(evaluate("13" + "2" * 16, 0), (-18, 1, 2, 2, 1, 0, 1, 16))

    def test_fall_cancels_dispatch(self):
        for policy in ("1" * 18, "13" + "2" * 16):
            reward, goal, _, _, lookups, *_ = evaluate(policy, 1, 33)
            self.assertEqual((reward, goal, lookups), (-231, 0, 3))

    def test_stay_and_miss(self):
        self.assertEqual(evaluate("2" * 18, 0), (-64, 0, 64, 1, 1, 63, 63, 0))
        slow = evaluate("0" * 18, 0, 2)
        self.assertAlmostEqual(slow[4], 1 + 1 / 3)
        self.assertEqual(slow[5], 1)
        self.assertEqual(evaluate("0" * 18, 0, 1), (-1, 0, 1, 1, 1, 0, 0, 0))

    def test_renewal(self):
        for prefix in ("0" * 15, "1" * 15, "2" * 15, "03" + "2" * 13):
            for suffix in itertools.product("0123", repeat=3):
                moves = prefix + "".join(suffix)
                for p in (0, 0.003, 0.75, 1):
                    expected = evaluate(moves, p)
                    for x, y in zip(renewal(moves, p), expected, strict=True):
                        self.assertAlmostEqual(x, y, places=9)

    def test_extra_and_altered_records(self):
        rows = []
        for band, budget in itertools.product((2, 3), (96, 192)):
            rows.append(f"case,24000,{band},{budget},0,432")
            rows.extend(["setup,1", "calls,1", "evidence,1"])
            for method in ("Primitive", "Force", "Suffix", "Interrupt"):
                rows.append(f"policy,{method},{'1' * 18},-18,1,0,0")
        raw = ("\n".join(rows) + "\n").encode()
        digest = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.xz"
            path.write_bytes(lzma.compress(raw))
            self.assertEqual(len(list(observations(path, 24000, digest, count=1))), 8)
            for changed, reason in [
                (raw + b"calls,1\n", "extra record"),
                (raw.replace(b"setup,1", b"setup,2"), "different observations"),
                (raw.replace(b"-18,", b"-17,"), "changed length"),
            ]:
                path.write_bytes(lzma.compress(changed))
                with self.assertRaisesRegex(ValueError, reason):
                    list(observations(path, 24000, digest, count=1))

    def test_invalid(self):
        for policy in ("12", "x" * 18):
            with self.assertRaises(ValueError):
                compile_runs(policy)
        with self.assertRaises(ValueError):
            evaluate("1" * 18, 1.2)
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken.xz"
            broken.write_bytes(lzma.compress(b"case,24000,2,96,0.01,432\n"))
            with self.assertRaisesRegex(ValueError, "missing setup"):
                list(observations(broken, 24000, "unused"))


if __name__ == "__main__":
    unittest.main()
