"""Exercise the panel runner with temporary worker outputs and no GPU."""

import io
import itertools
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run


def rust_log(log, **fields):
    payload = json.dumps({"verified": True, **fields})
    log.write_text(f"MCTS_LIVE_SOLO {payload}\ntest result: ok. 1 passed; 0 failed;\n")


class Runner(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(chdir(self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(sys, "platform", "linux"))
        self.anchor = self.root / "lake.json"
        self.anchor.write_text('{"task":"lake"}')
        self.workers = self.root / "workers"
        self.invoke = self.enterContext(patch.object(run, "invoke"))

    def worker(self, cmd, env, log, cwd):
        arm = log.stem.split("-")[1]
        self.assertEqual(env["MCTS_LIVE_VALUES_PATH"], str(self.anchor))
        if arm in ("alias", "published"):
            self.assertIsNone(cwd)
            self.assertEqual(cmd[0], self.root / "bin" / (arm + "-tests"))
            self.assertEqual(cmd[-1], "dqn::rolling::timing::live_solo_lake")
            fields = dict(arm=arm, adopt_ns=100) if arm == "published" else {}
            rust_log(log, **fields)
            return 0, 200, 300
        self.assertEqual(cwd, self.workers / ("control" if arm == "jax4" else arm))
        self.assertEqual(cmd[2:4], ["solo_jax.py", "lake"])
        self.assertEqual(cmd[4], log.with_suffix(".json").resolve())
        self.assertEqual(cmd[6], self.anchor)
        self.assertEqual(cmd[-5:], ["--repeat", "1", "--unroll", "4", "--default-xla"])
        bad = log.stem == "03-vjp"
        checks = dict(gradient={"close": True}, live={"close": not bad})
        cmd[4].write_text(json.dumps({"checks": checks}))
        log.touch()
        return int(bad), 200, 300

    def test_all_orders_and_staged_workers_survive_a_numerical_failure(self):
        self.invoke.side_effect = self.worker
        for arms in (("alias", "published", "jax4"), ("jax4", "vjp", "naive")):
            raw = Path(arms[0])
            args = ["run", str(raw), "lake.json", "bin", *arms]
            args.extend(["--workers", str(self.workers)])
            with patch.object(sys, "argv", args):
                run.main()
            orders = list(run.orders(arms, 2, known=run.RUNNERS))
            self.assertEqual(
                Counter(orders), Counter(list(itertools.permutations(arms)) * 2)
            )
            lines = (raw / "orders.jsonl").read_text().splitlines()
            expected = [
                (f"{i:02}-{a}", list(o)) for i, o in enumerate(orders, 1) for a in o
            ]
            for line, (name, order) in zip(lines, expected, strict=True):
                item = json.loads(line)
                self.assertEqual((item["name"], item["order"]), (name, order))
                failed = name == "03-vjp"
                self.assertEqual(item["code"], int(failed))
                self.assertIs(item["ok"], not failed)
                self.assertTrue((raw / (name + ".json")).is_file())
                self.assertTrue((raw / (name + ".log")).is_file())

    def one(self, arm):
        run.run(
            self.root, "lake", self.anchor, self.root / "bin", [arm], 1, self.workers
        )

    def test_missing_jax_output_cannot_be_accepted_as_a_rust_fit(self):
        def missing(cmd, env, log, cwd):
            rust_log(log)
            return 0, 200, 300

        self.invoke.side_effect = missing
        for arm in ("jax4", "vjp", "naive"):
            with self.subTest(arm=arm):
                with self.assertRaisesRegex(ValueError, "trial failed"):
                    self.one(arm)
                self.assertFalse((self.root / "orders.jsonl").exists())

    def test_jax_status_must_agree_with_both_gates(self):
        for code in (0, 1):
            checks = dict(gradient={"close": bool(code)}, live={"close": True})
            (self.root / "01-vjp.json").write_text(json.dumps({"checks": checks}))
            self.invoke.return_value = code, 200, 300
            with self.assertRaisesRegex(ValueError, "unexpected JAX status"):
                self.one("vjp")
            self.assertFalse((self.root / "orders.jsonl").exists())

    def test_published_requires_a_tag_and_a_nonnegative_integer_handoff(self):
        self.invoke.return_value = (0, 200, 300)
        for fields in (
            dict(arm="published"),
            dict(arm="alias", adopt_ns=1),
            dict(arm="published", adopt_ns=-1),
            dict(arm="published", adopt_ns=True),
        ):
            rust_log(self.root / "01-published.log", **fields)
            with self.assertRaisesRegex(ValueError, "missing optimizer handoff"):
                self.one("published")
            self.assertFalse((self.root / "orders.jsonl").exists())

    def test_joint_requires_workers_and_double_dqn_before_launch(self):
        for task, extra in (("lake", []), ("cliff", ["--workers", "workers"])):
            self.anchor.write_text(json.dumps({"task": task}))
            args = ["run", "out", str(self.anchor), "bin", "vjp", "naive", *extra]
            with patch.object(sys, "argv", args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    run.main()
            self.assertEqual(stopped.exception.code, 2)
            self.invoke.assert_not_called()

    def test_original_jax_control_can_still_use_the_current_directory(self):
        checks = dict(gradient={"close": True}, live={"close": True})
        (self.root / "01-jax4.json").write_text(json.dumps({"checks": checks}))
        self.invoke.return_value = 0, 200, 300
        run.run(self.root, "lake", self.anchor, self.root / "bin", ["jax4"], 1)
        self.assertIsNone(self.invoke.call_args.args[3])
        self.assertIs(json.loads((self.root / "orders.jsonl").read_text())["ok"], True)


if __name__ == "__main__":
    unittest.main()
