"""Check both service binders in their own import context without any records."""

import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


class BindingTests(unittest.TestCase):
    def test_committed_sources_and_new_keys(self):
        command = """
from study import panels, inventory
from panels import PREVIOUS
inventory()
with panels() as (api, service):
    keys = api.reveal()
    earlier = set((PREVIOUS / 'reveal.txt').read_text().splitlines())
    if len(keys) != 5 or earlier.intersection(k.hex() for k in keys.values()):
        raise ValueError('panel keys')
    try:
        service.binding("a0", keys["b0"])
    except ValueError:
        pass
    else:
        raise ValueError('crossed keys accepted')
"""
        subprocess.run([sys.executable, "-BS", "-c", command], cwd=HERE, check=True)


if __name__ == "__main__":
    unittest.main()
