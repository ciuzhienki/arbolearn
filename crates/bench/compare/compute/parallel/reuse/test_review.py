"""Exercise the offline verifier with constructed rows only."""

import unittest
from math import comb

import review


def blocks(epoch):
    scenes = [(epoch + offset) % 4 for offset in (0, 1, 3, 2)]
    scenes.insert(epoch % 5, 4)
    for scene in scenes:
        name = tuple(review.SHAPES)[scene]
        s, a, e, _, last, k = review.SHAPES[name]
        terms = {"mixed": 16416, "depot": e}.get(name, last * k)
        extra = 1600 if name == "mixed" else 0
        fields = (
            s,
            a,
            e,
            1,
            2,
            3,
            last,
            terms,
            last + extra,
            terms + extra * k,
            a - last + extra * (k - 1),
        )
        yield "\t".join(map(str, ("setup", epoch, name, *fields)))
        for i in range(3):
            j = (epoch + scene + i) % 3
            n = 8 if scene == 0 and j != 2 else 1
            for pos, arm in enumerate(review.group_order(epoch, scene, j)):
                price = 500 if arm == "static" else 1000
                yield f"time\t{epoch}\t{name}\t{review.ENTRIES[j]}\t{pos}\t{arm}\t{n}\t{n * price}"


def peaks():
    for epoch in range(5):
        for name in review.SHAPES:
            for entry in ("table", "street"):
                for arm in review.PEAKS[epoch:] + review.PEAKS[:epoch]:
                    value = 4096 + 10 * review.PEAKS.index(arm) + epoch
                    yield f"peak\t{epoch}\t{name}\t{entry}\t{arm}\t{value}"


class Review(unittest.TestCase):
    def test_coverage(self):
        def bound(k):
            return 60 * 2 * sum(comb(24, i) for i in range(k)) / 2**24

        self.assertLessEqual(bound(4), 0.05)
        self.assertGreater(bound(5), 0.05)
        self.assertEqual(review.paired(range(1, 25), [1] * 24), (12.5, 4, 21))
        self.assertFalse(review.passes((1.05, 1, 1.2)))
        self.assertTrue(review.passes((1.05, 1.001, 1.2)))

    def test_headers_and_gates(self):
        rows = (row for epoch in range(24) for row in blocks(epoch))
        samples, phases = review.parse(rows, range(24))
        data = review.summarize(samples, phases, review.memory(peaks()))
        self.assertEqual(len(data["latency.tsv"].splitlines()), 131)
        ratios = data["ratios.tsv"].splitlines()
        self.assertEqual(len(ratios), 61)
        memory = data["memory.tsv"].splitlines()
        self.assertEqual(len(memory), 11)
        for line in memory[1:]:
            self.assertEqual(
                list(map(int, line.split(b"\t")[2:])), [4098, 4108, 4118, 4128, 4138]
            )
        for line in ratios[1:]:
            fields = line.split(b"\t")
            self.assertEqual(fields[-1], b"1" if fields[3] == b"static" else b"0")
        self.assertEqual(review.size("local"), (8 * 3779, 8 * 4369, 8 * 1359))

    def test_partial(self):
        rows = list(blocks(24))
        review.parse(rows, [24])
        for bad in (rows[:-1], rows[::-1], rows + rows[-1:]):
            with self.assertRaises(ValueError):
                review.parse(bad, [24])
        with self.assertRaises(ValueError):
            review.paired([1] * 23, [1] * 23)
        with self.assertRaises(ValueError):
            review.memory(list(peaks())[:-1])

    def test_work(self):
        with self.assertRaises(ValueError):
            review.setup(
                "mixed", (192, 6176, 49184, 1, 2, 3, 2080, 16416, 2080, 16416, 4096)
            )
        with self.assertRaises(ValueError):
            review.setup("depot", (129, 4160, 32832, 1, 2, 3, 64, 64, 64, 64, 4096))
        with self.assertRaises(ValueError):
            review.setup(
                "last", (128, 4096, 32768, 1, 2, 3, 4096, 32768, 4096, 32768, 1)
            )


if __name__ == "__main__":
    unittest.main()
