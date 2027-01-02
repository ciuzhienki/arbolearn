# usage: anchors.py --records DIR
"""Recover the unrestricted mean-prior anchors from the first two panels."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from audit import batches
from measure import Results, render, select
from plan import fixed, read_salts


def derive(records):
    salts = read_salts(records / "seeds.json")
    matrices = []
    profiles = defaultdict(bytearray)
    for panel in ("dev", "validation"):
        result = Results()
        for batch in batches(records, salts, panel):
            result.add(panel, batch)
            if panel == "dev":
                for label, answers in batch.decisions.items():
                    profiles[(batch.task, batch.budget), label].extend(
                        r.action for r in answers
                    )
        matrices.append(result.matrix)
    winners, _ = select(*matrices)
    rows = []
    for key, tuned in sorted(winners.items()):
        task, budget = key
        eligible = [
            m for m in fixed(task) if m.startswith("mean-") and m.endswith("-0")
        ]

        def rank(panel, method, key=key):
            cell = matrices[panel][key][method]
            return cell.mean, cell.rows, method

        unique = {}
        for method in sorted(eligible, key=lambda m: rank(0, m)):
            unique.setdefault(bytes(profiles[key, method]), method)
        finalists = list(unique.values())[:4]
        anchor = min(finalists, key=lambda method: rank(1, method))
        rows.append(
            [
                task,
                budget,
                anchor,
                tuned,
                len(unique),
                *rank(0, anchor)[:2],
                *rank(1, anchor)[:2],
            ]
        )
    return render(
        "task B anchor tuned distinct dev_regret dev_rows validation_regret validation_rows",
        rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    sys.stdout.write(derive(parser.parse_args().records))
