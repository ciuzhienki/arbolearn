"""Finite model of two reverse tile repairs, independent of any return formula."""

import struct
import unittest
from itertools import product
from operator import eq


def word(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def rounded(state):
    return sum(struct.unpack(">d", struct.pack(">Q", x))[0] for x in state)


ZERO, ONE = (word(0.0),), (word(1.0),)
RETRY = word(float("nan"))
EXPONENT = word(float("inf"))
COLLISIONS = (
    (ZERO, (word(-0.0),)),
    (ONE + ZERO, ONE + (word(2.0**-54),)),
    (ONE + ZERO, ONE + (word(-0.0),)),
)
COPY = {ZERO: ZERO, ONE: ONE}
RESET = {ZERO: ZERO, ONE: ZERO}
SET = {ZERO: ONE, ONE: ONE}


def serial(blocks, terminal):
    heads = [terminal] * (len(blocks) + 1)
    for j in reversed(range(len(blocks))):
        heads[j] = blocks[j][heads[j + 1]]
    # The input tag distinguishes every possible change to the interior rows.
    rows = [(head[0], heads[j + 1]) for j, head in enumerate(heads[:-1])]
    return rows, tuple(heads[1:-1])


def repair(blocks, predictions, terminal, marked, same=eq):
    cache = [None, *predictions, terminal]
    rows, saved = [], []
    for j, block in enumerate(blocks):
        x = cache[j + 1]
        head = block[x]
        bad = marked and j > 0 and not same(head, cache[j])
        rows.append((RETRY if bad else head[0], x))
        if not marked:
            saved.append(head)

    touched = []
    right, changed = terminal, False
    for j in reversed(range(len(blocks))):
        retry = marked and j > 0 and rows[j][0] & EXPONENT == EXPONENT
        if changed or retry:
            touched.append(j)
            head = blocks[j][right]
            rows[j] = head[0], right
        else:
            head = cache[j] if marked else saved[j]
        if j:
            # Save this comparison before replacing the old prediction.
            changed = not same(head, cache[j])
            right = cache[j] = head
    return (rows, tuple(cache[1:-1])), tuple(touched)


class BoundaryTests(unittest.TestCase):
    def test_all_binary_maps(self):
        for alphabet in ((ZERO, ONE), *COLLISIONS):
            self.check_alphabet(alphabet)

    def check_alphabet(self, alphabet):
        maps = [
            dict(zip(alphabet, y, strict=True)) for y in product(alphabet, repeat=2)
        ]
        for n in range(1, 5):
            for blocks in product(maps, repeat=n):
                for terminal in alphabet:
                    truth = serial(blocks, terminal)
                    for guesses in product(alphabet, repeat=n - 1):
                        inputs = guesses + (terminal,)
                        changed = {i for i, x in enumerate(guesses) if x != truth[1][i]}
                        markers = {
                            i
                            for i in range(1, n)
                            if blocks[i][inputs[i]] != guesses[i - 1]
                        }
                        for marked in (False, True):
                            result, visits = repair(blocks, guesses, terminal, marked)
                            self.assertEqual(result, truth)
                            expected = changed | markers if marked else changed
                            self.assertEqual(
                                visits, tuple(sorted(expected, reverse=True))
                            )
                            warm = repair(blocks, result[1], terminal, marked)
                            self.assertEqual(warm, (truth, ()))

    def test_change_crosses_clean_tiles(self):
        blocks = (COPY, COPY, COPY, COPY, SET)
        guesses = tuple(block[ZERO] for block in blocks[1:])
        truth = serial(blocks, ZERO)
        # Only tile 3 fails verification. Replaying that tile alone leaves tile 0 stale.
        speculative = [f[x] for f, x in zip(blocks, guesses + (ZERO,), strict=True)]
        self.assertEqual(
            [j for j in range(1, 5) if speculative[j] != guesses[j - 1]], [3]
        )
        speculative[3] = blocks[3][speculative[4]]
        self.assertNotEqual(speculative[0][0], truth[0][0][0])
        self.assertEqual(repair(blocks, guesses, ZERO, False), (truth, (2, 1, 0)))
        self.assertEqual(repair(blocks, guesses, ZERO, True), (truth, (3, 2, 1, 0)))

    def test_change_stops_at_equal_head(self):
        blocks = (COPY, COPY, RESET, COPY, SET)
        guesses = tuple(block[ZERO] for block in blocks[1:])
        truth = serial(blocks, ZERO)
        # Tile 2 keeps its high word but consumes a different continuation.
        self.assertEqual(truth[0][2], (ZERO[0], ONE))
        self.assertEqual(repair(blocks, guesses, ZERO, False), (truth, (2,)))
        self.assertEqual(repair(blocks, guesses, ZERO, True), (truth, (3, 2)))

    def test_signed_zero_and_compensation(self):
        for old, new in COLLISIONS:
            self.assertEqual(rounded(old), rounded(new))
            padding = ZERO * (len(old) - 1)
            blocks = ({old: ZERO + padding, new: ONE + padding}, {old: new, new: new})
            truth = serial(blocks, old)
            for marked in (False, True):
                exact, _ = repair(blocks, (old,), old, marked)
                self.assertEqual(exact, truth)
                wrong, _ = repair(
                    blocks, (old,), old, marked, lambda a, b: rounded(a) == rounded(b)
                )
                self.assertNotEqual(wrong[0][0], truth[0][0])


if __name__ == "__main__":
    unittest.main()
