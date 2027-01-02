"""Decode every opposing pair and apply the timing and equivalence gates."""

from dataclasses import dataclass
from statistics import median

from panels import ARMS, PANELS, cells, combinations, require, roots

FORMAT = {
    "checks": "arm w b n mode median_a median_b median lo hi net_upper faster slower flag",
    "clocks": "arm w b n mode original_ns second_ns roots_a roots_b edges_a edges_b tree_bytes transfer_bytes",
    "startup": "arm key pack_a_ns pack_b_ns setup_a_ns setup_b_ns labels_a_ns labels_b_ns",
    "decision": "ab_rows aa_rows active faster robust slowdown unbounded confounded coupled_games advance",
}


def tree_bytes(w, b, n, mode):
    players = 2 if w == 4 else 1
    bytes_per_value = 4 if mode == "F16" else 8
    return n * (b + 1) * (4 * (6 + w) + bytes_per_value * (1 + 3 * players + w))


@dataclass
class Cell:
    startup: tuple
    digests: tuple
    a: list
    b: list


def parse(raw, expected):
    records = {}
    stream = iter(raw.decode("ascii").splitlines())
    for key, params in expected.items():
        w, b, n, seed, mode, order = params
        fields = next(stream, "").split()
        require(
            len(fields) == 19
            and fields[:9] == ["cell", key, *map(str, params), str(2 if w == 4 else 1)],
            "case identity",
        )
        size, *startup = map(int, fields[9:16])
        require(
            size == tree_bytes(w, b, n, mode) and min(startup) > 0, "tree or startup"
        )
        ids = tuple(fields[16:])
        require(
            all(len(x) == 16 and x == f"{int(x, 16):016x}" for x in ids)
            and ids[0] == roots(w, n, seed),
            "digests",
        )
        first, second = [], []
        for group in range(17):
            totals = [0, 0]
            for repeat in range(2):
                for slot in range(2):
                    row = next(stream, "").split()
                    arm = ((order >> group) & 1) ^ repeat ^ slot
                    require(
                        len(row) == 7
                        and row[:-1]
                        == ["clock", key, str(group), str(repeat), str(slot), "AB"[arm]]
                        and int(row[-1]) > 0,
                        "time, order or missing decision",
                    )
                    totals[arm] += int(row[-1])
            if group:
                first.append(totals[0])
                second.append(totals[1])
        records[key] = Cell(tuple(startup), ids, first, second)
    require(next(stream, None) is None, "trailing data")
    return records


def intervals(pair):
    a, b = ([y / x for x, y in zip(r.a, r.b, strict=True)] for r in pair)
    require(len(a) == len(b) == 16, "unpaired observations")
    values = sorted(a + b)
    return median(a), median(b), median(values), values[6], values[25]


def table(name, rows):
    header = FORMAT[name].split()
    lines = ["\t".join(header)]
    for row in rows:
        require(len(header) == len(row), f"columns in {name}")
        lines.append(
            "\t".join(
                format(x, ".10g") if isinstance(x, float) else str(x) for x in row
            )
        )
    return ("\n".join(lines) + "\n").encode()


def decision(checks):
    active, fast, robust, slow, pending, confounded = 0, 0, 0, 0, 0, 0
    passes = set()
    for arm, w, b, n, mode, ma, mb, _, lo, hi, net, x, y, flag in checks:
        if arm == "aa":
            confounded += flag
            continue
        pending += int(hi >= 1.05)
        slow += y
        if mode in ("T4", "T16"):
            active += 1
            fast += x
            if x and net < 0.95:
                robust += 1
                passes.add((w, b, n, mode))
    coupled = len(
        {w for w, b, n, mode in passes if b == 32 and (w, 128, n, mode) in passes}
    )
    require(len(checks) == 48 and active == 18, "comparison set")
    ok = int(coupled == 2 and not (slow or pending or confounded))
    return 30, 18, active, fast, robust, slow, pending, confounded, coupled, ok


def analyze(reveals, payload):
    runs = {arm: parse(payload[arm], cells(reveals, arm)) for arm in ARMS}
    require(
        all(r.digests == runs["ab"][key].digests for key, r in runs["aa"].items()),
        "unchanged output across control processes",
    )
    rows = {name: [] for name in FORMAT}
    controls = {}
    for arm in ("aa", "ab"):
        for w, b, n, mode in combinations(arm):
            keys = [f"{p}-{w}-{b}-{n}-{mode}" for p in PANELS]
            pair = [runs[arm][key] for key in keys]
            ma, mb, m, lo, hi = intervals(pair)
            matched = (w, b, n, mode)
            flag = fast = slow = 0
            net = "NA"
            if arm == "aa":
                controls[matched] = lo
                flag = int(
                    min(ma, mb) < 0.98 or max(ma, mb) > 1.02 or lo < 0.95 or hi > 1.05
                )
            else:
                fast = int(hi < 0.95 and max(ma, mb) < 1)
                slow = int(lo > 1.05 and min(ma, mb) > 1)
                if matched in controls:
                    net = hi / controls[matched]
            rows["checks"].append(
                (arm, *matched, ma, mb, m, lo, hi, net, fast, slow, flag)
            )
            a = median([x for r in pair for x in r.a]) / 2
            z = median([x for r in pair for x in r.b]) / 2
            rows["clocks"].append(
                (
                    arm,
                    *matched,
                    a,
                    z,
                    n * 1e9 / a,
                    n * 1e9 / z,
                    b * n * 1e9 / a,
                    b * n * 1e9 / z,
                    tree_bytes(*matched),
                    4 * n,
                )
            )
            for key, r in zip(keys, pair, strict=True):
                rows["startup"].append((arm, key, *r.startup))
    rows["decision"].append(decision(rows["checks"]))
    return {name + ".tsv": table(name, r) for name, r in rows.items()}
