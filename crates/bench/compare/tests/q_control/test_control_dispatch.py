"""Count operations in synthetic traces for the eager CUDA backend."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))

import control_profile as traces


class Dispatch(unittest.TestCase):
    def test_only_live_steps_after_an_internal_copy_reuse_the_selector(self):
        spec = {
            "engine": "graph",
            "method": "double",
            "steps": 6,
            "batch": 1,
            "boundary": "fit",
            "sync": 2,
        }
        data = {"spec": spec, "samples": [{"discount": d} for d in [1, 1, 1, 0, 1, 1]]}
        build = {"eager_cuda": True, "cube_linear": True, "activation_adjoint": True}
        header = {"problem": data, "build": build}
        groups = {"activation_float": {"calls": 44}, "gemm": {"calls": 100}}
        report = {"kernel_breakdown": groups}

        def check():
            traces.check_gemm(report, header, 2, "train", "gemm")
            traces.check_dispatch(report, header, 2)

        check()
        build["reuse_synced_scores"] = True
        with self.assertRaisesRegex(ValueError, "expected 92"):
            check()
        groups["gemm"]["calls"] = 92
        groups["activation_float"]["calls"] = 40
        check()
        spec["boundary"] = "step"
        with self.assertRaisesRegex(ValueError, "expected 100"):
            check()
        groups["gemm"]["calls"] = 100
        groups["activation_float"]["calls"] = 44
        check()

    def test_joint_fit_counts_a_single_online_product_pair_per_step(self):
        spec = {
            "engine": "graph",
            "method": "double",
            "steps": 6,
            "batch": 1,
            "boundary": "fit",
            "sync": 2,
        }
        data = {"spec": spec, "samples": [{"discount": d} for d in [1, 1, 1, 0, 1, 1]]}
        build = {"eager_cuda": True, "joint_rows": True, "reuse_synced_scores": True}
        header = {"problem": data, "build": build}

        def count(calls):
            report = {"kernel_breakdown": {"gemm": {"calls": calls}}}
            traces.check_gemm(report, header, 2, "train", "gemm")

        # Per fit, six training products of each kind, plus two
        # projections for each of five live successor batches.
        with self.assertRaisesRegex(ValueError, "expected 80"):
            count(92)
        count(80)
        spec["engine"] = "burn"
        count(92)
        spec.update(engine="graph", boundary="step")
        count(100)
        spec.update(boundary="fit", sync=1)
        count(80)
        spec["method"] = "dqn"
        count(80)
        spec["method"] = "returns"
        count(60)
        spec["method"] = "double"
        data["samples"] = [{"discount": 0}] * spec["steps"]
        count(60)

    def test_vendor_epilogue_keeps_only_the_activation_adjoint(self):
        build = {
            "eager_cuda": True,
            "cube_linear": True,
            "cube_lt": True,
            "activation_adjoint": True,
        }
        spec = {"engine": "graph", "method": "returns", "steps": 3}
        header = {"problem": {"spec": spec}, "build": build}
        groups = {
            "activation_back": {"calls": 6},
            "gemm": {"calls": 30},
            "vendor_epilogue": {"calls": 6},
        }
        report = {"kernel_breakdown": groups}
        self.assertEqual(traces.check_dispatch(report, header, 2), {"activation_": 6})
        traces.check_gemm(report, header, 2, "train", "gemm")
        for wrong in (0, 5, 7, 12):
            groups["activation_back"]["calls"] = wrong
            with self.assertRaisesRegex(ValueError, "expected 6 activation_"):
                traces.check_dispatch(report, header, 2)
        with self.assertRaisesRegex(ValueError, "expected 0 activation_"):
            traces.check_dispatch(report, header, 2, "infer")
        del groups["activation_back"]
        self.assertEqual(
            traces.check_dispatch(report, header, 2, "infer"), {"activation_": 0}
        )

    def test_dispatch_requires_the_device_work_including_mixed_live_batches(self):
        spec = {"engine": "graph", "method": "dqn", "steps": 3, "batch": 2}
        data = {"spec": spec, "samples": [{"discount": d} for d in [0, 1, 0, 0, 1, 1]]}
        build = dict.fromkeys(
            ("cube_adam", "cube_root", "checked_gradients", "row_losses", "eager_cuda"),
            True,
        )
        header = {"problem": data, "build": build}
        groups = {
            "step_kernel_x": {"calls": 16},
            "step_kernel_y": {"calls": 8},
            "first_kernel_abc": {"calls": 4},
            "guard_hash": {"calls": 6},
            "selected_huber_f32": {"calls": 6},
        }
        report = {"kernel_breakdown": groups}
        self.assertEqual(traces.check_dispatch(report, header, 2)["step_kernel_"], 24)
        spec["method"] = "returns"
        with self.assertRaisesRegex(ValueError, "first_kernel"):
            traces.check_dispatch(report, header, 2)
        del groups["first_kernel_abc"]
        self.assertEqual(traces.check_dispatch(report, header, 2)["first_kernel_"], 0)
        del groups["selected_huber_f32"]
        with self.assertRaisesRegex(ValueError, "selected_huber"):
            traces.check_dispatch(report, header, 2)
        spec["engine"] = "schedule"
        self.assertEqual(traces.check_dispatch(report, header, 2), {})
        spec["engine"] = "burn"
        build["eager_cuda"] = False
        self.assertEqual(traces.check_dispatch(report, header, 2), {})
        build["eager_cuda"] = None
        with self.assertRaisesRegex(ValueError, "missing resolved CUDA"):
            traces.check_dispatch(report, header, 2)
        header["build"] = {}
        self.assertEqual(traces.check_dispatch(report, header, 2), {})

    def test_grouped_adam_is_exact_and_exclusive_to_fixed_graphs(self):
        spec = {"engine": "graph", "steps": 3}
        build = {"eager_cuda": True, "cube_adam": True, "grouped_adam": True}
        header = {"problem": {"spec": spec}, "build": build}
        group = {"calls": 6}
        report = {"kernel_breakdown": {"step_kernel_x": group}}
        self.assertEqual(traces.check_dispatch(report, header, 2), {"step_kernel_": 6})
        group["calls"] = 24
        with self.assertRaisesRegex(ValueError, "expected 6 step_kernel_"):
            traces.check_dispatch(report, header, 2)
        for engine in ("gradient", "burn"):
            spec["engine"] = engine
            self.assertEqual(
                traces.check_dispatch(report, header, 2)["step_kernel_"], 24
            )
        spec["engine"] = "graph"
        del build["grouped_adam"]
        self.assertEqual(traces.check_dispatch(report, header, 2)["step_kernel_"], 24)
        group["calls"] = 6
        with self.assertRaisesRegex(ValueError, "expected 24 step_kernel_"):
            traces.check_dispatch(report, header, 2)

    def test_mean_combines_slope_and_scalar_only_on_multiple_rows(self):
        spec = {"engine": "graph", "steps": 3, "batch": 7}
        build = dict.fromkeys(("eager_cuda", "row_losses", "weighted_slope"), True)
        header = {"problem": {"spec": spec}, "build": build}
        groups = {"selected_huber_x": {"calls": 6}}
        report = {"kernel_breakdown": groups}
        with self.assertRaisesRegex(ValueError, "expected 6 weighted_slope_"):
            traces.check_dispatch(report, header, 2)
        groups["weighted_slope_a"] = {"calls": 4}
        groups["weighted_slope_b"] = {"calls": 2}
        self.assertEqual(traces.check_dispatch(report, header, 2)["weighted_slope_"], 6)
        self.assertEqual(traces.check_dispatch(report, header, 2, "infer"), {})
        spec["batch"] = 1
        with self.assertRaisesRegex(ValueError, "expected 0 weighted_slope_"):
            traces.check_dispatch(report, header, 2)
        del groups["weighted_slope_a"], groups["weighted_slope_b"]
        self.assertEqual(traces.check_dispatch(report, header, 2)["weighted_slope_"], 0)

    def test_dedicated_adam_symbol_cannot_be_faked_by_equal_totals(self):
        spec = {"engine": "graph", "steps": 3}
        build = dict.fromkeys(
            ("eager_cuda", "cube_adam", "grouped_adam", "split_adam_kernels"), True
        )
        header = {"problem": {"spec": spec}, "build": build}
        groups = {"step_kernel_x": {"calls": 1}, "step_kernel_group_x": {"calls": 5}}
        report = {"kernel_breakdown": groups}
        with self.assertRaisesRegex(ValueError, "expected 6 step_kernel_group_"):
            traces.check_dispatch(report, header, 2)
        groups["step_kernel_group_y"] = groups.pop("step_kernel_x")
        self.assertEqual(
            traces.check_dispatch(report, header, 2),
            {"step_kernel_": 6, "step_kernel_group_": 6},
        )
        spec["engine"] = "gradient"
        groups["step_kernel_x"] = {"calls": 18}
        with self.assertRaisesRegex(ValueError, "expected 0 step_kernel_group_"):
            traces.check_dispatch(report, header, 2)
        groups.clear()
        groups["step_kernel_x"] = {"calls": 24}
        self.assertEqual(
            traces.check_dispatch(report, header, 2)["step_kernel_group_"], 0
        )

    def test_projection_with_adjoints_requires_a_mask_per_backward(self):
        spec = {"engine": "graph", "steps": 3, "batch": 2}
        data = {"spec": spec, "samples": [{"discount": d} for d in [0, 1, 0, 0, 1, 1]]}
        build = dict.fromkeys(("cube_linear", "activation_adjoint", "eager_cuda"), True)
        header = {"problem": data, "build": build}
        groups = {"activation_forward": {"calls": 2}}
        report = {"kernel_breakdown": groups}
        self.assertEqual(
            traces.check_dispatch(report, header, 2, "infer"), {"activation_": 2}
        )
        for method, count in (("double", 14), ("dqn", 10), ("returns", 6)):
            spec["method"] = method
            groups["activation_forward"]["calls"] = count
            groups["activation_gradient"] = {"calls": 6}
            self.assertEqual(
                traces.check_dispatch(report, header, 2), {"activation_": count + 6}
            )
            del groups["activation_gradient"]
            with self.assertRaisesRegex(ValueError, "activation_"):
                traces.check_dispatch(report, header, 2)

    def test_gradient_fit_reuses_synced_scores_without_grouping_adam_or_rows(self):
        spec = {
            "engine": "gradient",
            "boundary": "fit",
            "steps": 3,
            "batch": 1,
            "sync": 2,
            "method": "double",
        }
        data = {"spec": spec, "samples": [{"discount": 1}] * 3}
        build = dict.fromkeys(
            (
                "eager_cuda",
                "cube_adam",
                "checked_gradients",
                "grouped_adam",
                "split_adam_kernels",
                "grouped_refresh",
                "reuse_synced_scores",
                "joint_rows",
            ),
            True,
        )
        header = {"problem": data, "build": build}
        groups = {
            "refresh_kernel_x": {"calls": 3},
            "guard_x": {"calls": 3},
            "step_kernel_x": {"calls": 12},
            "gemm": {"calls": 25},
        }
        report = {"kernel_breakdown": groups}
        # Three updates, with one selector forward saved after the target copy.
        traces.check_gemm(report, header, 1, "train", "gemm")
        counts = traces.check_dispatch(report, header, 1)
        self.assertEqual(counts["step_kernel_group_"], 0)
        spec["boundary"] = "step"
        with self.assertRaisesRegex(ValueError, "expected 27"):
            traces.check_gemm(report, header, 1, "train", "gemm")
        groups["gemm"]["calls"] = 27
        traces.check_gemm(report, header, 1, "train", "gemm")
        self.assertEqual(traces.check_dispatch(report, header, 1), counts)

    def test_gradient_refresh_is_one_launch_per_step_only_on_new_binaries(self):
        spec = {"engine": "gradient", "steps": 3}
        build = {"eager_cuda": True, "grouped_refresh": True}
        header = {"problem": {"spec": spec}, "build": build}
        groups = {"refresh_kernel_f32": {"calls": 6}}
        report = {"kernel_breakdown": groups}
        self.assertEqual(
            traces.check_dispatch(report, header, 2), {"refresh_kernel_": 6}
        )
        groups.clear()
        with self.assertRaisesRegex(ValueError, "refresh_kernel_"):
            traces.check_dispatch(report, header, 2)
        self.assertEqual(traces.check_dispatch(report, header, 2, "infer"), {})
        spec["engine"] = "graph"
        self.assertEqual(traces.check_dispatch(report, header, 2), {})
        spec["engine"] = "gradient"
        del build["grouped_refresh"]
        self.assertEqual(traces.check_dispatch(report, header, 2), {})

    def test_legacy_projection_counts_forward_calls_only(self):
        spec = {"engine": "gradient", "steps": 3, "batch": 2}
        data = {"spec": spec, "samples": [{"discount": d} for d in [0, 1, 0, 0, 1, 1]]}
        header = {"problem": data, "build": {"eager_cuda": True, "cube_linear": True}}
        group = {"calls": 0}
        report = {"kernel_breakdown": {"bias_relu_f32": group}}
        for rule, count in (("double", 14), ("dqn", 10), ("returns", 6)):
            spec["method"] = rule
            group["calls"] = count
            self.assertEqual(
                traces.check_dispatch(report, header, 2), {"bias_relu_": count}
            )
            group["calls"] -= 1
            with self.assertRaisesRegex(ValueError, "bias_relu_"):
                traces.check_dispatch(report, header, 2)
        header["build"]["cube_adam"] = True
        group["calls"] = 2
        self.assertEqual(
            traces.check_dispatch(report, header, 2, "infer"), {"bias_relu_": 2}
        )

    def test_product_counts_expose_partial_fallback_and_missing_gradients(self):
        spec = {"engine": "graph", "steps": 3, "batch": 2}
        data = {"spec": spec, "samples": [{"discount": d} for d in [0, 1, 0, 0, 1, 1]]}
        header = {"problem": data, "build": {"eager_cuda": True}}
        groups = {"SGEMM_tn": {"calls": 2}, "splitKreduce": {"calls": 1}}
        report = {"kernel_breakdown": groups}
        for method, calls in (("double", 46), ("dqn", 38), ("returns", 30)):
            spec["method"] = method
            groups["sgemm_nn"] = {"calls": calls - 2}
            self.assertEqual(
                traces.check_gemm(report, header, 2, "train", "sgemm")["calls"], calls
            )
            groups["sgemm_nn"]["calls"] -= 1
            groups["matmul_entry"] = {"calls": 1}
            with self.assertRaisesRegex(ValueError, "products matching"):
                traces.check_gemm(report, header, 2, "train", "sgemm")
        groups["sgemm_nn"]["calls"] = 2
        self.assertEqual(
            traces.check_gemm(report, header, 2, "infer", "sgemm")["calls"], 4
        )
        spec["engine"] = "schedule"
        with self.assertRaisesRegex(ValueError, "eager"):
            traces.check_gemm(report, header, 2, "train", "sgemm")


if __name__ == "__main__":
    unittest.main()
