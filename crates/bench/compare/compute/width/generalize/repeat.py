# usage: repeat.py (--records DIR | --fresh DIR)
"""Validate the stable first choice on skipped menus before the frozen audit."""

import hashlib
import runpy
from unittest.mock import patch

import panels

original = panels.arm


def checked_arm(row, name, costs, menus, g, signature):
    if name != "exact" or 0 not in costs:
        return original(row, name, costs, menus, g, signature)
    cells = []
    for cell, n, (_, root, _, _) in zip(row[5:], costs, menus, strict=True):
        if n == 0:
            cell, sep, first = cell.rpartition(",")
            panels.require(sep and first == str(root.mean[0]), "skipped prior")
        cells.append(cell)
    # The original reader expects four fields for this controller. Hash the unmodified five-field cells as recorded.
    result = original([*row[:5], *cells], name, costs, menus, g, hashlib.sha256())
    signature.update(("\t".join([name, *row[5:]]) + "\n").encode())
    return result


if __name__ == "__main__":
    with patch.object(panels, "arm", checked_arm):
        runpy.run_path(str(panels.HERE / "review.py"), run_name="__main__")
