import unittest

from spending import use_probes


class BudgetTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertFalse(use_probes(0, 768))
        self.assertTrue(use_probes(1, 768))
        self.assertFalse(use_probes(18, 96))
        self.assertTrue(use_probes(19, 96))
        for n, cap in [(-1, 96), (1185, 768), (0, 0)]:
            with self.assertRaises(ValueError):
                use_probes(n, cap)


if __name__ == "__main__":
    unittest.main()
