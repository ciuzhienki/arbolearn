"""The data tools that the template manages, which pack, fetch, and verify groups.

This package only adds the provenance and review rules of Arbolearn to them.
"""

import sys
from pathlib import Path

TOOLS = str(Path(__file__).resolve().parents[1] / "data")
sys.path.insert(0, TOOLS)
try:
    import archive
    import catalog
finally:
    sys.path.remove(TOOLS)

__all__ = ["archive", "catalog"]
