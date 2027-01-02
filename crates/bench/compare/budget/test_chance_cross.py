"""Protect the distinction between fixed estimates, fresh allocation and actual play."""

import csv
import io
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import chance_cross as study


def case(task="Lake", panel=9400, offset=0, n=8, **edits):
    states, width, draws, trust = study.TASKS[task]
    moves = {
        "Lake": "00000x0x000xx00x",
        "Cliff": "0" * 37 + "x" * 11,
        "Contracts": "0" * 9,
    }
    row = dict.fromkeys(study.HEADER, 0)
    covered = len(states) * (4 if n == 8 else width)
    row.update(
        task=task,
        panel=panel,
        seed=1000 * panel + offset,
        budget=n,
        trust=trust,
        draws_a=draws,
        draws_b=draws,
        roots=len(states),
        slots=0 if task == "Contracts" else 2,
        visited=covered,
        new_visited=covered,
        rows=n * len(states),
        new_rows=n * len(states),
    )
    for p in study.POLICIES:
        row[p + "_moves"] = moves[task]
        row[p + "_j"] = -5 if task == "Cliff" else 0
    return row | edits


def table(rows, columns=study.HEADER):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


class Study(unittest.TestCase):
    def test_hold_the_short_comparator_fixed_for_all_three_readouts(self):
        short = SimpleNamespace(
            play_j=1, new_play_j=3, q_j=9, new_q_j=8, leader_j=7, new_leader_j=7
        )
        long = SimpleNamespace(
            play_j=3, new_play_j=3, q_j=-1, new_q_j=1, leader_j=1, new_leader_j=2
        )
        case, stats = study.retention(short, long)
        self.assertEqual(case["opportunity"], 2)
        # Both play policies reached 3, so Play keeps the absolute gain
        # without any remaining difference from centering. Q does the reverse.
        self.assertEqual(stats["retained"]["play"], 2)
        self.assertEqual(stats["matched"]["play"], 0)
        self.assertEqual(stats["retained"]["q"], 0)
        self.assertEqual(stats["matched"]["q"], 2)
        self.assertEqual(stats["loss"]["leader"], 1)
        self.assertEqual(stats["loss"]["filter"], -1)
        self.assertEqual(stats["loss"]["rescore"], -1)

    def test_leader_data_require_the_original_fit_and_a_real_dropped_choice(self):
        rows = [case(n=n) for n in study.BUDGETS]
        raw = table(rows).getvalue().splitlines()[1:]
        digest = sha256("".join(line + "\n" for line in raw).encode()).hexdigest()
        index = f"panel,task,seed,sha256\n9400,Lake,9400000,{digest}\n"
        for r in rows:
            r.update(
                dropped=0,
                leader_j=0,
                leader_moves=r["q_moves"],
                new_dropped=0,
                new_leader_j=0,
                new_leader_moves=r["q_moves"],
            )

        def read():
            return study.read(table(rows, study.HEADER + study.LEADERS), leaders=True)

        study.verify_prefix(read(), io.StringIO(index))
        rows[0]["new_rows"] -= 1
        with self.assertRaisesRegex(ValueError, "changed original fit"):
            study.verify_prefix(read(), io.StringIO(index))
        rows[0]["dropped"] = 1
        with self.assertRaisesRegex(ValueError, "removed Q count"):
            read()

    def test_reject_bad_pairs_and_negative_controls(self):
        for edits in (
            {"panel": 9300},
            {"trust": "nan"},
            {"slots": 5},
            {"new_rows": 43},
            {"visited": 43},
            {"chance": "nan"},
            {"new_chance": 1e-7},
            {"error": "inf"},
            {"fixed_j": 1},
            {"fixed_moves": "10000x0x000xx00x"},
            {"task": "Contracts", "slots": 2},
            {"task": "Contracts", "new_play_moves": "100000000"},
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                study.read(
                    table([case(**edits), case(task=edits.get("task", "Lake"), n=128)])
                )
        with self.assertRaisesRegex(ValueError, "missing budget"):
            study.read(table([case()]))
        with self.assertRaisesRegex(ValueError, "duplicate budget"):
            study.read(table([case(), case()]))

    @patch.object(study, "FITS", 2)
    def test_clip_before_pairing_and_count_ties(self):
        rows = [
            case(task, panel, i, n)
            for task in study.TASKS
            for panel in study.PANELS
            for i in range(2)
            for n in study.BUDGETS
        ]
        # The first fit loses 0.5 under play and 0.25 under fixed Q.
        # The second fit ties. New play keeps part of the first loss.
        rows[0].update(
            play_j=0.5,
            play_moves="10000x0x000xx00x",
            chance=1,
            fixed_j=0.25,
            fixed_moves="20000x0x000xx00x",
            new_play_j=0.125,
            new_play_moves="30000x0x000xx00x",
        )
        out = study.analyze(table(reversed(rows)))
        losses = {
            r["name"]: r
            for r in out["summary"]
            if (r["panel"], r["task"], r["metric"]) == (9400, "Lake", "loss")
        }
        self.assertEqual(losses["direct"]["mean"], 0.125)
        self.assertEqual(losses["allocation"]["mean"], -0.125)
        self.assertEqual(losses["readout"]["mean"], -0.1875)
        self.assertAlmostEqual(losses["total"]["se"], 0.1875)
        self.assertEqual(losses["total"]["ties"], 1)
        self.assertEqual(out["work"][0]["q_to_fixed"], 1)
        self.assertFalse(study.screen(out["summary"]))
        with self.assertRaisesRegex(ValueError, "incomplete panels"):
            study.analyze(table(rows[2:]))

    def test_worse_long_score_cannot_pass_even_when_short_drops_more(self):
        rows = [
            {"panel": p, "task": t, "metric": k, "name": "total", "mean": m, "se": 0}
            for p in study.PANELS
            for t in ("Lake", "Cliff")
            for k, m in (("loss", -1), ("gain", 1), ("j128", 0))
        ]
        self.assertTrue(study.screen(rows))
        rows[-1]["mean"] = -1
        self.assertFalse(study.screen(rows))


if __name__ == "__main__":
    unittest.main()
