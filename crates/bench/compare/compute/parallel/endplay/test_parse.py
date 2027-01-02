"""Synthetic endplay transcripts. No compiler, model weights, or saved observations."""

import io
import unittest
from unittest.mock import Mock

if __package__:
    from .parse import read
else:
    from parse import read

# Empty squares 1, 8, and 52..63. Both placements flip square 9.
WIPE = ((1 << 52) - 1 - 2 - 256 - 512, 512, 0, 0)
LIVE = (WIPE[0] - (1 << 35), WIPE[1] + (1 << 35), 0, 0)
WIDE = (0x7E7E7F7F7F, 0x84FF8181808080, 1, 0)
MOVES = [48, 49, 51, 52, 53, 54, 57, 58]


def check(commands, text, boards=(LIVE,), labels=None):
    path = Mock()
    path.open.return_value = io.StringIO(f"READY\t{len(boards)}\t19\n{text}")
    return read(path, list(boards), commands, labels)


def case(method, budget, cap, header, body, board=LIVE, audit=True):
    command = f"id {method} {budget} {cap} 0 1 0 {str(audit).lower()}"
    text = f"Q id {header}\nR id 0 {body}\nEND id\n".replace(" ", "\t")
    ready, reports = check([command], text, [board])
    if ready != 19:
        raise AssertionError("readiness time")
    return reports["id"]


class Labels(unittest.TestCase):
    def test_first_best_in_legal_order_across_queries(self):
        commands = ["d D 0 1 1 1 4 false", "l L 0 1 1 1 4 false"]
        first = "E\td\t2\nL\td\t1\t1\t0\nEND\td\n"
        full = "E\tl\t3\nL\tl\t1\t1\t0\nL\tl\t1\t8\t0\nEND\tl\n"
        boards = [WIPE, LIVE]
        labels = {1: {8: 0, 1: 0}}
        ready, data = check(commands, first + full, boards, labels)
        self.assertEqual((ready, data["l"]), (19, {"ns": 3, "labels": labels}))
        self.assertEqual(data["d"]["labels"], {1: {1: 0}})
        wrong = first.replace("1\t1\t0", "1\t8\t0")
        with self.assertRaises(ValueError):
            check(commands, wrong + full, boards)
        with self.assertRaises(ValueError):
            check(commands[:1], wrong, boards, labels)
        with self.assertRaises(ValueError):
            check(commands[:1], first, boards, {0: {1: 1, 8: 1}})
        for change in ("8\t-2", "1\t0", "7\t1", "8\t1"):
            with self.assertRaises(ValueError):
                check(commands, first + full.replace("8\t0", change), boards)

    def test_scores_and_strict_envelope(self):
        cmds = ["x X 0 1 0 1 0 false"]
        text = "X\tx\t0" + "\t0" * 65 + "\t-0.5\nEND\tx\n"
        self.assertEqual(check(cmds, text)[1]["x"]["scores"][0], [0.0] * 65 + [-0.5])
        for bad in (
            text[:-1],
            text + "\n",
            text.replace("END", "end"),
            text.replace("x", "y"),
            text.replace("-0.5", "nan"),
            text.replace("-0.5", "1e309"),
            text.replace("-0.5", "0\t1"),
            text.replace("\t-0.5", ""),
        ):
            with self.assertRaises(ValueError):
                check(cmds, bad)
        with self.assertRaises(ValueError):
            check(cmds * 2, text * 2)
        for cmd in ("x X 0 1 1 1 0 false", "x X 0 1 0 1 -1 true", cmds[0] + "\n"):
            with self.assertRaises(ValueError):
                check([cmd], text)


class Costs(unittest.TestCase):
    def test_direct_and_all_children_ignore_budget(self):
        z = case("Z", 32, 1, "10 1 0 4 1 1", "1 0.125 0 0 1:0.5:0 8:0.5:0")
        self.assertEqual(
            z,
            {
                "ns": 10,
                "waves": 1,
                "terminal": 0,
                "model_ns": 4,
                "unique": 1,
                "calls": [1],
                "rows": {
                    0: {
                        "action": 1,
                        "value": 0.125,
                        "transitions": 0,
                        "depth": 0,
                        "policy": {1: 0.5, 8: 0.5},
                        "counts": {1: 0, 8: 0},
                    }
                },
            },
        )
        a = case("A", 0, 128, "20 2 0 10 3 1 2", "8 0 2 1 1:0:1 8:1:1")
        self.assertEqual(a["calls"], [1, 2])
        with self.assertRaises(ValueError):
            case("Z", 0, 1, "10 1 0 4 1 1", "8 0.1 0 0 1:0.5:0 8:0.5:0")

    def test_recursive_credits_and_repeated_terminal_visits(self):
        row = "1 0.9 2 1 1:0.5:4 8:0.5:4"
        for method, cap, waves in (
            ("K25", 8, 2),
            ("K1", 1, 3),
            ("T16", 1, 3),
            ("W16", 1, 3),
        ):
            r = case(method, 8, cap, f"10 {waves} 2 3 1 1", row, WIPE)
            self.assertEqual(r["terminal"], 2)
            self.assertEqual(sum(r["rows"][0]["counts"].values()), 8)
        with self.assertRaises(ValueError):
            case("K1", 8, 8, "10 2 0 3 3 1 2", row)
        with self.assertRaises(ValueError):
            case("K1", 8, 8, "10 2 0 3 3 1 2", row, WIPE)

    def test_recursive_unique_and_credit_support(self):
        # Credits split 3:1 over the two children. The first has two descendants.
        row = "1 0.1 4 2 1:0.6:3 8:0.4:1"
        case("K1", 4, 4, "10 3 0 4 5 1 2 2", row)
        for header in ("10 3 0 4 2 1 2 2", "10 3 0 4 5 1 3 1"):
            with self.assertRaises(ValueError):
                case("K1", 4, 4, header, row)
        for bad in ("8 0.1 4 2 1:0.6:3 8:0.4:1", "1 0.1 4 2 1:0.6:4 8:0.4:0"):
            with self.assertRaises(ValueError):
                case("K1", 4, 4, "10 3 0 4 5 1 2 2", bad)

    def test_flat_tickets_and_early_exits(self):
        row = "8 0 8 4 1:0:1 8:1:1"
        case("F4", 8, 8, "10 5 0 5 0 1 2 2 2 2", row, audit=False)
        case("F4", 8, 8, "10 2 2 4 1 1", "1 1 2 1 1:1:1 8:0:1", WIPE)
        case("F8", 8, 8, "10 2 1 4 1 1", "1 1 1 1 1:1:1 8:0:0", WIPE)
        for bad in (
            row.replace("8 4", "7 4"),
            row.replace("1:0:1", "1:0:2"),
            row.replace("8:1:1", "8:0.9:1"),
            row.replace("8 0", "2 0"),
        ):
            with self.assertRaises(ValueError):
                case("F4", 8, 8, "10 5 0 5 0 1 2 2 2 2", bad, audit=False)

    def test_halving_counts_and_separate_training_policy(self):
        # Four candidates get two visits each and two get another four.
        body = "48 0.25 16 4 " + " ".join(
            f"{a}:{0.3 if a == 58 else 0.1}:{v}"
            for a, v in zip(MOVES, [6, 6, 2, 2, 0, 0, 0, 0], strict=True)
        )
        header = "100 17 0 66 0" + " 1" * 17
        for rule in ("T4", "M4", "Q4", "U4", "P4", "R4", "V4"):
            case(rule, 16, 1, header, body, WIDE, False)
        for method, bad in (
            ("T16", body),
            ("W4", body),
            ("T4", body.replace("48 0.25", "51 0.25")),
            ("T4", body.replace("0.1:6", "0.1:5").replace("0.1:2", "0.1:3")),
        ):
            with self.assertRaises(ValueError):
                case(method, 16, 1, header, bad, WIDE, False)

    def test_reject_wrong_costs_and_legal_slots(self):
        body = "1 0.99 2 1 1:1:1 8:0:1"
        for header in (
            "20 2 0 7 0 1 2",
            "20 2 0 7 4 1 2",
            "20 2 0 7 3 2 1",
            "20 2 0 7 3 1 1 1",
            "20 2 0 7 3 1 3",
            "20 3 0 7 3 1 2",
            "20 2 0 21 3 1 2",
            "20 2 0 7 3 1 0 2",
            "20 2 1 7 2 1 1",
        ):
            with self.assertRaises(ValueError):
                case("A", 0, 128, header, body)
        for bad in ("8:0:1 1:1:1", "1:1:1 1:0:1", "1:1:1", "1:1:1 8:0:-1"):
            with self.assertRaises(ValueError):
                case("A", 0, 128, "20 2 0 7 3 1 2", "1 0.99 2 1 " + bad)

    def test_physical_limit_and_mixed_width_serial(self):
        header = "Q\tz\t20\t1\t0\t7\t1\t256\t1\n"
        rows = "".join(f"R\tz\t{i}\t1\t0\t0\t0\t1:0.5:0\t8:0.5:0\n" for i in range(257))
        commands = ["z Z 0 1 0 257 0 true"]
        text = header + rows + "END\tz\n"
        check(commands, text, [LIVE] * 257)
        with self.assertRaises(ValueError):
            check(commands, text.replace("256\t1", "255\t2"), [LIVE] * 257)
        outputs = [
            "Q a 20 9 0 10 0 2 2 2 1 1 1 1 1 1",
            "R a 0 1 1 2 1 1:1:1 8:0:1",
            "R a 1 48 1 8 1 " + " ".join(f"{a}:{int(a == 48)}:1" for a in MOVES),
            "END a",
        ]
        check(
            ["a A 0 1 0 2 0 false"],
            ("\n".join(outputs) + "\n").replace(" ", "\t"),
            [LIVE, WIDE],
        )


if __name__ == "__main__":
    unittest.main()
