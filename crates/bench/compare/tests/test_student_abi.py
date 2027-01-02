"""CUDA library identity is independent of the shared object name and the clock check."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[4] / "crates/device/bench"),
]

import _isolated as gpu
from test_student_compare import driver, pair


class CudaIdentity(unittest.TestCase):
    def test_mapping_deduplicates_aliases_and_checks_plugins(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(gpu, "Path", return_value=Path(folder)),
        ):

            def snapshot(pid, common, plugin):
                maps = Path(folder) / str(pid) / "maps"
                maps.parent.mkdir()
                maps.write_text(
                    "0-1 r-xp 0 1:1 5 /drv/libcuda.so.1\n"
                    f"0-2 r-xp 0 1:2 {common} /lib/libcudnn.so.9\n"
                    f"1-3 r-xp 0 1:2 {common} /other/libcudnn.so.9.9\n"
                    f"1-3 r-xp 0 1:2 {plugin} /other/libcudnn_cnn.so.9\n"
                )
                ids = {}
                names = gpu.cuda_libs(pid, identities=ids)
                self.assertEqual(
                    names, {"cuda": ["libcuda.so.1"], "cudnn": ["libcudnn.so.9"]}
                )
                return ids

            a = snapshot(1, 7, 13)
            self.assertTrue(gpu.compare_cuda_files(a, snapshot(2, 7, 13))["matched"])
            out = gpu.compare_cuda_files(a, snapshot(3, 7, 14))
            self.assertFalse(out["matched"])
            self.assertEqual(out["different"], ["cudnn_cnn"])
            out = gpu.compare_cuda_files(a, snapshot(4, 8, 13))
            self.assertEqual(out["different"], ["cudnn"])

    def test_unobserved_or_duplicate_files_cannot_certify_a_pair(self):
        a = {"cuda": {1}, "cudnn": {2}, "cublas": {3}}
        b = {"cuda": {1}}
        self.assertTrue(gpu.compare_cuda_files(a, b)["matched"])
        self.assertFalse(gpu.compare_cuda_files({}, a)["matched"])
        b["cudnn"] = {2, 3}
        out = gpu.compare_cuda_files(b, b)
        self.assertFalse(out["matched"])
        self.assertEqual(out["duplicates"], ["cudnn"])

    def test_keep_all_clock_matched_pairs_after_a_library_mismatch(self):
        a = pair() | {"cuda_files": {"matched": True}}
        b = pair() | {"cuda_files": {"matched": False}}
        self.assertTrue(driver.summary([a, a])["files_matched"])
        for stale in [b, pair()]:
            result = driver.summary([a, stale])
            self.assertTrue(result["clock_matched"])
            self.assertFalse(result["files_matched"])
            self.assertEqual(len(result["rust"]["blocks_ns"]), 2)


if __name__ == "__main__":
    unittest.main()
