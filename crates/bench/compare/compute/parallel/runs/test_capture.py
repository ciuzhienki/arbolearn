"""Exercise commitments, scheduler, host budgets and both replay readers offline."""

import tempfile
import unittest
from pathlib import Path

import capture as c
import review
from test_readout import raw

REVEAL = "".join(f"{i:064x}\n" for i in range(8))
PAIRS = {a: {"ab": "1" * 64, "ba": "2" * 64} for a in c.ARCH}


def logs(arch):
    cpu, nice = review.MACHINE[arch]
    header = {
        "architecture": arch,
        "binaries": PAIRS[arch],
        "kernel": "example",
        "loader": "example",
        "python": "example",
        "cpu": cpu,
        "nice": nice,
        "resolution_ns": 1,
    }
    yield c.encode(header)
    for i, (order, args) in enumerate(c.tasks(REVEAL), 1):
        text = c.CHECK if i <= 2 else raw(int(args[1]), int(args[2]), order).decode()
        yield c.encode([order, args, 10**8 * i, 10**7, 9000, 999, text])


class Capture(unittest.TestCase):
    def test_schedule(self):
        jobs = list(c.schedule(REVEAL))
        self.assertEqual(len(jobs), 16)
        self.assertEqual(jobs[0][:3], ("a", "ab", 37))
        self.assertEqual([o for _, o, _, _ in jobs[::2]], ["ab", "ba"] * 4)
        self.assertEqual(len({x for _, _, s, _ in jobs for x in range(s, s + 8)}), 64)
        for bad in (REVEAL[:-2], "0" * 64 + "\n" + REVEAL, REVEAL[:65] * 8):
            with self.assertRaises(ValueError):
                list(c.schedule(bad))

    def test_derived(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            for arch in c.ARCH:
                (base / f"{arch}.jsonl").write_bytes(b"".join(logs(arch)))
            results = review.evaluate(base, PAIRS, REVEAL)
            self.assertEqual(len(results["different.tsv"].splitlines()), 1)
            self.assertEqual(len(results["work.tsv"].splitlines()), 105)
            counts = [r.split() for r in results["work.tsv"].splitlines()[1:]]
            self.assertTrue(
                all(
                    r[-2] == r[-1]
                    for r in counts
                    if r[1] in (b"late", b"rare", b"mask")
                )
            )
            total = sum(
                int(r[-2])
                * (
                    19
                    if r[2] == b"32"
                    else 145
                    if r[1] in (b"tiny", b"narrow8")
                    else 37
                )
                for r in counts
            )
            for arch in c.ARCH:
                self.assertEqual(
                    int(results[arch + "-decision.tsv"].splitlines()[1].split()[-2]),
                    total * 2,
                )

    def test_schedule_substitution(self):
        arch = c.ARCH[0]
        body = b"".join(logs(arch))
        for bad in (
            body.replace(b'"cpu":2', b'"cpu":1', 1),
            body.replace(b'"--panel","37"', b'"--panel","36"', 1),
            body.replace(b'"--check"', b'"--other"', 1),
            body.replace(b"10000000,9000", b"9,9000"),
            body.replace(b'"ab":', b'"ab":"x","ab":', 1),
            body[:-1],
            body + b"[]\n",
        ):
            self.assertTrue(body != bad)
            with self.assertRaises(ValueError):
                review.host(arch, PAIRS, REVEAL, bad)


if __name__ == "__main__":
    unittest.main()
