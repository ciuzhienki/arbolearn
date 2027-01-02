"""Regenerate every uniform world from its seed and check both first reports."""

from scoring import INDEX, KEYS, Draw, require


def points(x, g, t, c, previous, action):
    side = 2 * c.bit_count()
    vote = g if t == side else int(side > t)
    return 6 * (vote == action) + 2 * (x == action) - (t > 0 and previous != action)


def difference(key, g, cues, table):
    t, x, c, r = key
    initial = points(x, g, t, c, r & 1, 1) - points(x, g, t, c, r & 1, 0)
    value = initial
    left, right = 2 * r, 2 * r + 1
    for i, new in enumerate(cues, t + 1):
        c = 2 * c + new
        a = table[INDEX[i, x, c, left]]
        b = table[INDEX[i, x, c, right]]
        value += points(x, g, i, c, right & 1, b) - points(x, g, i, c, left & 1, a)
        left, right = 2 * left + a, 2 * right + b
    return value


class Paired:
    def __init__(self, seed):
        self.draw = Draw(seed ^ 0x29342CD164AEB7C1)
        self.extra = Draw(seed ^ 0x57A801EA0F4780BF)

    def audit(self, counts, raw, greedy):
        n, ones, correct = counts
        deployed = [[int(row[5] > 0) for row in trial] for trial in raw]
        for k in reversed(range(170)):
            key = KEYS[k]
            t, x, c, r = key
            caps = (4, 8) if t else (32, 32)
            base = random = fixed = tail = 0
            aligned = [0, 0]
            for j in range(1, caps[1] + 1):
                g = int(self.draw(n + 2) < ones + 1)
                delta = points(x, g, t, c, r & 1, 1) - points(x, g, t, c, r & 1, 0)
                base += delta
                random += delta
                if t == 3:
                    fixed += delta
                    aligned[1] += delta
                    if j <= caps[0]:
                        aligned[0] += delta
                else:
                    cues = []
                    for u in range(t, 3):
                        cues.append(x ^ int(self.draw(3 * n + 2) > correct))
                        report = self.draw(2)
                        if u == t:
                            random += 2 * report - 1
                    fixed += difference(key, g, cues, greedy)
                    for level in range(2):
                        if j <= caps[level]:
                            aligned[level] += difference(key, g, cues, deployed[level])
                for level in range(2):
                    if j == caps[level]:
                        require(
                            raw[level][k][3:7] == (base, random, aligned[level], fixed),
                            "paired trial",
                        )
            for j in range(1, (6 - 2 * t) * caps[1] + 1):
                g = int(self.extra(n + 2) < ones + 1)
                tail += points(x, g, t, c, r & 1, 1) - points(x, g, t, c, r & 1, 0)
                for level in range(2):
                    if j == (6 - 2 * t) * caps[level]:
                        require(
                            raw[level][k][7] == tail + raw[level][k][3], "wide trial"
                        )
