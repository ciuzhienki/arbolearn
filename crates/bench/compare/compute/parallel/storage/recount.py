"""Rebuild the first block of rollout costs from the recorded visit counts."""

from panel import CELLS, direct, require

M = (1 << 64) - 1


def random_words(seed):
    def rot(x, k):
        return ((x << k) | (x >> (64 - k))) & M

    state = []
    for _ in range(4):
        seed = (seed + 0x9E3779B97F4A7C15) & M
        x = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & M
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
        state.append(x ^ (x >> 31))
    a, b, c, d = state
    while True:
        yield (rot((a + d) & M, 23) + a) & M
        a, b, c, d = a ^ b ^ d, b ^ c ^ a, c ^ a ^ ((b << 17) & M), rot(d ^ b, 45)


def shuffled(words, seq):
    row = list(seq)
    for n in reversed(range(2, len(row) + 1)):
        x = next(words)
        while x < 2**64 % n:
            x = next(words)
        j = x % n
        row[j], row[n - 1] = row[n - 1], row[j]
    return row


def strata(words, n, array):
    masks = []
    cols = []
    for _ in range(48):
        if array:
            if not masks:
                masks = shuffled(words, range(1, n))
            mask = masks.pop()
            flip = next(words) >> 63
            subsets = [iter(shuffled(words, range(k, k + n // 2))) for k in (0, n // 2)]
            bins = [
                next(subsets[(flip + (r & mask).bit_count()) % 2]) for r in range(n)
            ]
        else:
            bins = shuffled(words, range(n))
        step = 65536 // n
        cols.append([i * step + ((next(words) >> 48) % step) for i in bins])
    return list(zip(*cols, strict=True))


def tapes(case, name, counts):
    rng = random_words(case.planner)
    bank = [random_words(next(rng)) for _ in range(8)]
    n = counts[0]
    if name in ("Latin", "Array"):
        return [strata(bank[0], n, name == "Array")] * 8
    shared = name in ("Shared", "Pairs", "Twin")
    halves = name in ("Separate", "Pairs")
    output = []
    for i, num in enumerate([max(counts)] if shared else counts):
        rows = [
            [next(bank[i]) >> 48 for _ in range(48)]
            for _ in range(num // (2 if halves else 1))
        ]
        if halves:
            rows += [[65535 - v for v in row] for row in rows]
        output.append(rows)
    return output * 8 if shared else output


def recount(case, name, play):
    z = tapes(case, name, play.visits)
    words = random_words(case.layout)
    weather, demand = (
        shuffled(words, range(512))
        if CELLS[case.cell][1] == "scrambled"
        else range(512)
        for _ in range(2)
    )
    totals = [0] * 8
    failures = spikes = hits = early = 0
    for r in range(max(play.visits)):
        seen = {}
        for i, n in enumerate(play.visits):
            if r >= n:
                continue
            state = case.state
            for k in range(24):
                t, b, g, w = state
                arm = case.order[i] if k == 0 else direct(state)
                j = seen.setdefault(state, i) if name == "XDD" and k else i
                h = weather[z[j][r][2 * k] // 128]
                d = demand[z[j][r][2 * k + 1] // 128]
                spike = d >= 512 - case.q
                noise = 16 if spike else int(d >= 384) - int(d < 128)
                price = (
                    2,
                    2,
                    2,
                    2,
                    2,
                    2,
                    6,
                    6,
                    6,
                    4,
                    4,
                    4,
                    4,
                    4,
                    4,
                    4,
                    4,
                    6,
                    6,
                    6,
                    6,
                    6,
                    4,
                    4,
                )[t]
                gap = price // 2 + 2 + w + noise - arm - b
                fee = price * arm + (g - arm) ** 2
                if gap > 0:
                    fee += 256 + 32 * gap
                    failures += 1
                    hits += spike
                if gap < -31:
                    fee += 2 * (-31 - gap)
                spikes += spike
                early += spike and k == 0
                totals[i] += fee
                state = (
                    (t + 1) % 24,
                    max(0, min(31, -gap)),
                    arm,
                    int(h >= (128 if w else 448)),
                )
            totals[i] -= 3 * state[1]
    require(
        tuple(totals) == play.sums
        and (failures, spikes, hits, early)
        == (play.failures, play.spikes, play.hits, play.early),
        f"independent recount failed for {name}",
    )


def sample(trials):
    for case, plays in trials:
        if case.index:
            break
        for name in case.names:
            recount(case, name, plays[name])
