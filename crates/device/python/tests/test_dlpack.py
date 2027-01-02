"""DLPack ownership and optional checks with real CUDA consumers."""

import gc
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

from arbolearn_native import CudaTargets, RootBatch

CUDA = os.getenv("ARBOLEARN_TEST_CUDA", os.getenv("MCTS_TEST_CUDA")) == "1"
CONSUMER = os.getenv("ARBOLEARN_TEST_DLPACK", os.getenv("MCTS_TEST_DLPACK"))


def decisions(device):
    return RootBatch([[2.0, 0.0, 2.0], [-1.0, 3.0, 2.0]], cuda=device).prepare()


class CpuBoundary(unittest.TestCase):
    def test_host_arrays_need_no_cuda_protocol(self):
        with self.assertRaisesRegex(BufferError, "CUDA"):
            decisions(None).cuda_targets()
        roots = RootBatch([[0.0, 1.0]])
        with self.assertRaisesRegex(BufferError, "CUDA"):
            roots.cuda_targets()
        with self.assertRaisesRegex(ValueError, "counts"):
            roots.cuda_targets(use_visits=True)
        with self.assertRaisesRegex(ValueError, "elite"):
            roots.cuda_targets(elite=3)


@unittest.skipUnless(CUDA, "requires a CUDA build and device")
class Export(unittest.TestCase):
    @unittest.skipUnless(CONSUMER == "torch", "set ARBOLEARN_TEST_DLPACK=torch")
    def test_fresh_buffers_do_not_alias_retained_search_or_scores(self):
        import torch
        from test_forest import PARAMS, model

        roots = RootBatch(
            [[2.0, 0.0, 2.0], [4.0, 5.0, 6.0]],
            counts=[[0, 3, 0], [4, 2, 0]],
            critic=[[1.0, 2.0, 3.0], [-4.0, 0.0, -1.0]],
            cuda=0,
        )
        trees = model(0).search([1, 0, 1], **PARAMS, retain_tree=True)
        rules = {"interior": {"keep_prediction": True}, "root": {"use_visits": True}}
        for export, read in [
            (roots.cuda_targets, roots.targets),
            (
                lambda: roots.cuda_targets(use_visits=True),
                lambda: roots.targets(use_visits=True),
            ),
            (lambda: trees.cuda_targets(**rules), lambda: trees.targets(**rules)),
            (trees.cuda_improved_targets, lambda: trees.improved_decisions().targets()),
        ]:
            expected = read()
            for _ in range(2):
                labels = export()
                for array, reference in zip(labels, expected, strict=True):
                    tensor = torch.from_dlpack(array)
                    self.assertEqual(tensor.tolist(), reference)
                    tensor.fill_(-18.0)
                self.assertEqual(read(), expected)

    def test_failed_request_leaves_the_snapshot_available(self):
        labels = decisions(0).cuda_targets()
        self.assertIsInstance(labels, CudaTargets)
        policy, value = labels
        self.assertEqual(policy.shape, (2, 3))
        self.assertEqual(value.shape, (2,))
        self.assertEqual(policy.__dlpack_device__(), (2, 0))
        for invalid in ({"stream": -2}, {"stream": 0}, {"dl_device": (1, 0)}):
            with self.assertRaises(BufferError):
                policy.__dlpack__(**invalid)
        with self.assertRaises(BufferError):
            policy.__dlpack__(stream=-1, copy=True)
        copied = policy.__dlpack__(copy=True, max_version=(1, 0))
        self.assertIn('"dltensor_versioned"', repr(copied))
        legacy = policy.__dlpack__(stream=-1, copy=False, max_version=(0, 8))
        current = value.__dlpack__(dl_device=(2, 0), max_version=(1, 0))
        self.assertIn('"dltensor"', repr(legacy))
        self.assertIn('"dltensor_versioned"', repr(current))
        for item in labels:
            with self.assertRaisesRegex(BufferError, "consumed"):
                item.__dlpack__()
        # The original capsules have no consumer. Their destructors own the memory.
        del legacy, current
        gc.collect()

    def test_one_export_cannot_be_claimed_twice(self):
        array = decisions(0).cuda_targets().policy

        def take(_):
            try:
                return array.__dlpack__(max_version=(1, 0))
            except BufferError:
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            calls = list(executor.map(take, range(8)))
        self.assertEqual(sum(x is not None for x in calls), 1)

    @unittest.skipUnless(CONSUMER == "torch", "set ARBOLEARN_TEST_DLPACK=torch")
    def test_torch_can_write_after_transfer_without_changing_the_source(self):
        import torch

        batch = decisions(0)
        original = batch.targets()
        fixed = batch.with_critic(RootBatch([[6.0, 1.0, 4.0], [3.0, 4.0, 0.0]], cuda=0))
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            arrays = fixed.cuda_targets()
            other = torch.from_dlpack(arrays.policy.__dlpack__(copy=True))
            policy, value = map(torch.from_dlpack, arrays)
            self.assertNotEqual(policy.data_ptr(), other.data_ptr())
            self.assertEqual(policy.tolist(), original.policy)
            self.assertEqual(value.tolist(), [5.0, 4.0])
            policy.zero_()
            self.assertEqual(other.tolist(), original.policy)
            value.fill_(17.0)
        stream.synchronize()
        self.assertEqual(batch.targets(), original)
        self.assertEqual(fixed.targets().value, [5.0, 4.0])
        self.assertEqual(fixed.targets().policy, original.policy)

    @unittest.skipUnless(CONSUMER == "cupy", "set ARBOLEARN_TEST_DLPACK=cupy")
    def test_cupy_retains_storage_after_the_last_rust_reference(self):
        import cupy as cp

        with cp.cuda.Stream(non_blocking=True) as stream:
            p, v = map(cp.from_dlpack, decisions(0).cuda_targets())
            gc.collect()
            for _ in range(32):
                decisions(0).cuda_targets()
            self.assertEqual(p.get().tolist(), [[0.5, 0.0, 0.5], [0.0, 1.0, 0.0]])
            self.assertEqual(v.get().tolist(), [2.0, 3.0])
        stream.synchronize()

    @unittest.skipUnless(CONSUMER == "jax", "set ARBOLEARN_TEST_DLPACK=jax")
    def test_jax_receives_a_device_array_without_a_second_copy(self):
        import jax

        with jax.enable_x64():
            arrays = decisions(0).cuda_targets()
            p, v = (jax.dlpack.from_dlpack(x, copy=False) for x in arrays)
            self.assertEqual(p.device.platform, "gpu")
            self.assertEqual(v.dtype.name, "float64")
            self.assertEqual(v.tolist(), [2.0, 3.0])
            self.assertEqual(p.tolist(), [[0.5, 0.0, 0.5], [0.0, 1.0, 0.0]])
