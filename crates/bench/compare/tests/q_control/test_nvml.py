"""Read-only single-device telemetry with a simulated NVML library."""

import ctypes as c
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "crates/device/bench"))

from _isolated import device_bytes, sm_clock


class NvmlReaders(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "platform", "linux"))
        self.load = self.enterContext(patch.object(c, "CDLL"))
        self.lib = self.load.return_value
        self.lib.nvmlInit_v2.return_value = 0
        self.lib.nvmlDeviceGetCount_v2.side_effect = self.count
        self.lib.nvmlDeviceGetHandleByIndex_v2.side_effect = self.handle
        self.devices = 1

    def count(self, out):
        c.cast(out, c.POINTER(c.c_uint))[0] = self.devices
        return 0

    def handle(self, index, out):
        self.assertEqual(index, 0)
        c.cast(out, c.POINTER(c.c_void_p))[0] = 123
        return 0

    def test_disabled_and_non_linux_never_load_the_library(self):
        for reader in (device_bytes, sm_clock):
            with reader(False) as read:
                self.assertIsNone(read)
            with patch.object(sys, "platform", "darwin"), reader(True) as read:
                self.assertIsNone(read)
        self.load.assert_not_called()

    def test_missing_library_symbol_or_failed_init(self):
        self.load.side_effect = OSError
        with device_bytes(True) as read:
            self.assertIsNone(read)
        self.load.side_effect = None
        del self.lib.nvmlDeviceGetMemoryInfo
        with device_bytes(True) as read:
            self.assertIsNone(read)
        self.lib.nvmlInit_v2.assert_not_called()
        self.lib.nvmlInit_v2.return_value = 9
        with sm_clock(True) as read:
            self.assertIsNone(read)
        self.lib.nvmlInit_v2.assert_called_once_with()
        self.lib.nvmlShutdown.assert_not_called()

    def test_only_one_device_is_unambiguous_and_all_init_calls_are_balanced(self):
        for self.devices in (0, 2):
            for reader in (device_bytes, sm_clock):
                with reader(True) as read:
                    self.assertIsNone(read)
        get = self.lib.nvmlDeviceGetHandleByIndex_v2
        get.assert_not_called()
        self.devices = 1
        get.side_effect = None
        get.return_value = 4
        with device_bytes(True) as read:
            self.assertIsNone(read)
        get.assert_called_once()
        self.lib.nvmlDeviceGetCount_v2.side_effect = lambda _: 3
        with sm_clock(True) as read:
            self.assertIsNone(read)
        get.assert_called_once()
        self.assertEqual(self.lib.nvmlShutdown.call_count, 6)

    def test_device_usage_is_a_fresh_unsigned_64_bit_sample_in_bytes(self):
        del self.lib.nvmlDeviceGetClockInfo
        series = iter([2**34 + 7, None, 0])

        def memory(handle, out):
            self.assertEqual(handle.value, 123)
            used = next(series)
            if used is None:
                return 8
            self.assertEqual(c.sizeof(out._obj), 24)
            row = c.cast(out, c.POINTER(c.c_ulonglong * 3)).contents
            row[:] = 2**35, 2**35 - used, used
            return 0

        query = self.lib.nvmlDeviceGetMemoryInfo
        query.side_effect = memory
        with device_bytes(True) as read:
            self.load.assert_called_once_with("libnvidia-ml.so.1")
            query.assert_not_called()
            self.assertEqual([read(), read(), read()], [2**34 + 7, None, 0])
            self.lib.nvmlShutdown.assert_not_called()
        self.lib.nvmlShutdown.assert_called_once_with()

    def test_repeated_contexts_reuse_the_memory_record_type(self):
        query = self.lib.nvmlDeviceGetMemoryInfo
        with device_bytes(True):
            first = query.argtypes[1]
        with device_bytes(True):
            self.assertIs(query.argtypes[1], first)
        self.assertEqual(self.lib.nvmlShutdown.call_count, 2)

    def test_sm_domain_in_mhz_and_cleanup_on_caller_error(self):
        del self.lib.nvmlDeviceGetMemoryInfo

        def clock(handle, domain, out):
            self.assertEqual((handle.value, domain), (123, 1))
            c.cast(out, c.POINTER(c.c_uint))[0] = 1350
            return 0

        query = self.lib.nvmlDeviceGetClockInfo
        query.side_effect = clock
        with self.assertRaisesRegex(OSError, "caller"), sm_clock(True) as read:
            self.assertEqual(read(), 1350)
            query.side_effect = None
            query.return_value = 7
            self.assertIsNone(read())
            raise OSError("caller")
        self.lib.nvmlShutdown.assert_called_once_with()
