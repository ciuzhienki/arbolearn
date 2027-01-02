"""Synthetic fixtures for the paired return study. No experiment data needed."""

import csv
import io
import unittest

import coupling as c


def fixture(task="lake", seed=None, n=32, tail="a", critic="a"):
    # An endpoint plan with one live transition. In this synthetic case
    # the individual forecasts are noisy, so their average reduces risk.
    row = dict.fromkeys(c.HEADER, 0)
    row.update(
        task=task,
        seed=seed if seed is not None else c.seeds(task)[0],
        train=n,
        tail=tail,
        critic=critic,
        model_draws=c.DRAWS[task] * (1 if tail in (critic, "real") else 2),
        label_steps=13 * n,
        train_real=13 * n if tail == "real" else n,
        train_sim=0 if tail == "real" else 12 * n,
        train_leaves=4 * n,
        deploy_real=1,
        deploy_leaves=1,
        ensemble_leaves=2,
        n_step=1,
        w1=1,
        one_mse=2,
        full_mse=2,
        single_mse=2,
        oracle_mse=2,
        ensemble_mse=1,
    )
    return row


def sample(rows):
    source = io.StringIO()
    writer = csv.DictWriter(source, c.HEADER)
    writer.writeheader()
    writer.writerows(rows)
    source.seek(0)
    return source


def cell(n=32):
    return {a: fixture("lake", None, n, *a) for a in c.ARMS}


class CouplingTests(unittest.TestCase):
    def test_all_seeds_are_paired_once_and_work_is_shared(self):
        rows = (
            fixture(task, seed, n, *arm)
            for task in reversed(c.DRAWS)
            for seed in reversed(c.seeds(task))
            for n in reversed(c.PREFIXES)
            for arm in reversed(c.ARMS)
        )
        panel = c.load(sample(rows))
        result = c.summarize(panel)
        self.assertEqual(len(result["pairs"]), 384)
        self.assertEqual(len(result["summary"]), 36)
        self.assertEqual(len(result["arms"]), 30)
        self.assertFalse(c.passes(result["summary"]))
        for r in result["summary"]:
            self.assertEqual(r["seeds"], 64)
            self.assertEqual(r["se"], 0)
            self.assertEqual(r["losses"], 64 if r["control"] == "ensemble" else 0)
        self.assertEqual(
            c.work(panel),
            {
                "model_draws": 128 * sum(c.DRAWS.values()),
                "label_steps": 192 * 512 * 13,
                "real": 192 * 512 * 13,
                "sim": 192 * 512 * 12 * 2,
                "shared_leaves": 192 * 512 * (6 * 4 - 4),
                "table_entries": 192 * 512 * 13 * 6,
            },
        )

    def test_mean_of_risks_is_distinct_from_risk_of_average(self):
        data = cell()
        for arm, risk in zip(c.ARMS, [4, 8, 10, 2, 5, 7], strict=True):
            data[arm]["full_mse"] = risk
        data["a", "b"].update(oracle_mse=1.5, oracle_gap=0.001)
        pair, arms = c.per_seed(data)
        self.assertEqual(pair["cross_minus_same"], 0)
        self.assertEqual(pair["cross_minus_ensemble"], 5)
        self.assertEqual(pair["real_minus_one"], 4)
        self.assertEqual(pair["cross_oracle_mse"], 1.75)
        self.assertEqual(pair["cross_oracle_gap"], 0.0005)
        self.assertEqual(arms["ensemble"]["model_draws"], arms["cross"]["model_draws"])
        self.assertEqual(arms["ensemble"]["train_real"], 0)
        self.assertEqual(arms["ensemble"]["deploy_leaves"], 2)
        self.assertEqual(arms["one"]["deploy_leaves"], 1)

    def test_paired_se_and_unrounded_ties(self):
        data = [
            {"seed": 41, "x": 1, "y": 2},
            {"seed": 42, "x": 10_002, "y": 10_000},
            {"seed": 43, "x": 1e-13, "y": 0},
        ]
        stats = c.paired(data, "x", "y")
        self.assertEqual([stats[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        self.assertEqual(stats["worst_seed"], 42)
        self.assertEqual(stats["delta"], (1 + 1e-13) / 3)
        self.assertAlmostEqual(stats["se"], 7**0.5 / 3, places=12)

    def test_all_three_primary_comparisons_must_be_strict(self):
        data = [
            {
                "task": t,
                "train": n,
                "method": "cross",
                "control": "ensemble",
                "mean_plus_2se": 1 if n == 32 else -1,
            }
            for t in c.DRAWS
            for n in c.PREFIXES
        ]
        self.assertTrue(c.passes(data))
        data[-1]["mean_plus_2se"] = 0
        self.assertFalse(c.passes(data))
        with self.assertRaisesRegex(ValueError, "incomplete screen"):
            c.passes(data[:-1])

    def test_duplicate_missing_nonfinite_and_unregistered_data(self):
        row = fixture()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            c.load(sample([row, row]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            c.load(sample([row]))
        with self.assertRaisesRegex(ValueError, "header"):
            c.load(io.StringIO("wrong\n"))
        for key, bad in [
            ("fit_bias", "inf"),
            ("one_mse", "nan"),
            ("seed", 0),
            ("train", 128),
            ("critic", "c"),
            ("train_sim", 0.5),
        ]:
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "row 2"):
                c.load(sample([{**row, key: bad}]))

    def test_reject_invalid_risk_identities_and_inconsistent_costs(self):
        for update in (
            {"w1": 0.8},
            {"w1": 1.1, "w2": -0.1},
            {"full_bias": 0.25},
            {"oracle_mse": 3},
            {"change_squared": 1},
            {"model_cross": 1, "critic_cross": -0.5, "change_squared": -0.5},
            {"ensemble_bias": 2},
            {"fit_diagonal": 1, "fit_cross": -2},
            {"deploy_leaves": 2},
            {"model_draws": 352},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                c.validate({**fixture(), **update})
        real = fixture(tail="real")
        real.update(
            w1=0, w4=1, n_step=4, deploy_real=sum(c.LAKE[:4]), deploy_leaves=c.LAKE[4]
        )
        c.validate(real)
        # A discount factor in the cost column is a protocol error.
        real["deploy_real"] *= 0.9
        with self.assertRaisesRegex(ValueError, "deployment cost"):
            c.validate(real)

    def test_shared_labels_models_and_forecasts_match_both_prefixes(self):
        for key in (
            "one_mse",
            "ensemble_mse",
            "oracle_mse",
            "train_sim",
            "label_steps",
        ):
            a, b = cell(), cell(512)
            b["a", "b"][key] += 1
            with self.subTest(field=key), self.assertRaises(ValueError):
                c.check_pair(a, b)
        a, b = cell(), cell(512)
        for row in [*a.values(), *b.values()]:
            row["ensemble_mse"] = 2.1
        with self.assertRaisesRegex(ValueError, "ensemble risk"):
            c.check_pair(a, b)

    def test_unequal_noise_levels_prevent_perfect_cancellation(self):
        a, b = cell(), cell(512)
        for row in [*a.values(), *b.values()]:
            row.update(one_mse=4 if row["critic"] == "a" else 1, ensemble_mse=0)
        with self.assertRaisesRegex(ValueError, "ensemble risk"):
            c.check_pair(a, b)

    def test_infeasible_additional_trajectories_are_detected(self):
        a, b = cell(), cell(512)
        for row in b.values():
            row["label_steps"] = 2 * 512
        with self.assertRaisesRegex(ValueError, "trajectory length"):
            c.check_pair(a, b)

    def test_a_fixed_tail_has_one_horizon_cost_and_last_step_risk(self):
        for key in ("deploy_sim", "single_mse", "deploy_leaves", "full_mse"):
            rows = [fixture(critic=i) for i in ("a", "b", "a")]
            for r in rows:
                r.update(n_step=13, w1=0, w4=1, deploy_sim=2.1, deploy_leaves=0.5)
            target = rows[1] if key == "single_mse" else rows[2]
            target[key] += 0.125
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, key):
                c.check_laws(rows)


if __name__ == "__main__":
    unittest.main()
