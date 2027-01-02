"""Integer view of a fixed network and a deterministic stream of legal histories."""

import hashlib
import json
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

COLUMNS = "ABCDEFGHJKLMNOPQRST"
PASS = 361
P = 10**12
Q = 10**9
UNIT = 1 << 24
BETAS = (1, 4)
COUNTS = (1, 4)
WEIGHTS = "kata1-b6c96-s115648256-d17228996.txt.gz"
MODEL = "178ea3ee8ad293b2e1b776e5dc553d980dd3907ad15930885767e03eda1dd733"
URL = "https://media.katagotraining.org/uploaded/networks/models/kata1/" + WEIGHTS


def expect(flag, message):
    if not flag:
        raise ValueError(message)


def checksum(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def player(turn):
    return "BW"[turn % 2]


def coordinate(i):
    expect(type(i) is int and 0 <= i <= PASS, "invalid action")
    return "pass" if i == PASS else COLUMNS[i % 19] + str(19 - i // 19)


def inquiry(index, actions, policy):
    return {
        "id": str(index),
        "moves": [[player(t), coordinate(i)] for t, i in enumerate(actions)],
        "initialPlayer": "B",
        "boardXSize": 19,
        "boardYSize": 19,
        "komi": 7.5,
        "rules": "tromp-taylor",
        "maxVisits": 1,
        "includePolicy": policy,
    }


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def probability(number):
    expect(type(number) in (int, Decimal) and 0 <= number <= 1, "invalid probability")
    return number


def prior(probabilities):
    expect(len(probabilities) == PASS + 1, "policy length")
    values = []
    for x in probabilities:
        if type(x) in (int, Decimal) and x == -1:
            values.append(0)
        else:
            values.append(max(1, round(probability(x) * P)))
    expect(values[PASS] and abs(sum(values) - P) <= P // 10000, "policy mass")
    return tuple(values)


def decode(obj, turn, policy):
    expect("warning" not in obj and "error" not in obj, "engine diagnostic")
    expect(obj["turnNumber"] == turn and obj["isDuringSearch"] is False, "turn")
    root = obj["rootInfo"]
    expect(root["currentPlayer"] == player(turn), "wrong player")
    expect(root["visits"] == 1 and not obj["moveInfos"], "unexpected search")
    with localcontext(prec=48, rounding=ROUND_HALF_EVEN):
        white = round((2 * probability(root["winrate"]) - 1) * Q)
        vector = prior(obj["policy"]) if policy else ()
    return white, vector


def signed(white, turn):
    """Read a successor from the viewpoint of the mover on the parent turn."""
    expect(type(white) is int and -Q <= white <= Q, "white margin")
    return white if turn % 2 else -white


def factor(q, beta):
    """Round a positive exponential once, with an explicit enclosure."""
    expect(
        type(q) is int and -Q <= q <= Q and type(beta) is int and beta in BETAS, "score"
    )
    if not q:
        return UNIT
    with localcontext(rounding=ROUND_HALF_EVEN) as ctx:
        for precision in (32, 64, 128):
            ctx.prec = precision
            y = (Decimal(q * beta) / Q).exp()
            # Include rounding of both exp and scaling by the power of two.
            lo = round((y.next_minus() * UNIT).next_minus())
            hi = round((y.next_plus() * UNIT).next_plus())
            if lo == hi:
                return lo
    raise ArithmeticError("could not certify the integer weight")


def weights(prices, q, beta):
    expect(len(prices) == len(q) > 0, "empty or misaligned scores")
    expect(all(type(x) is int and x > 0 for x in prices), "nonpositive prior")
    low = factor(-Q, beta)
    high = factor(Q, beta)
    return (
        tuple(p * low for p in prices),
        tuple(p * high for p in prices),
        tuple(p * factor(x, beta) for p, x in zip(prices, q, strict=True)),
    )


def integer(seed, n):
    """Rejection on independent domain-separated words for one menu."""
    expect(0 < n < 2**64, "menu length")
    bound = (2**64 // n) * n
    for attempt in range(2**32):
        word = hashlib.shake_256(seed + attempt.to_bytes(4, "little")).digest(8)
        value = int.from_bytes(word, "little")
        if value < bound:
            return value % n
    raise ArithmeticError("word stream exhausted")


def continuation(key, game, turn, p):
    """Exclude passing while generating histories for the input panel."""
    expect(len(p) == PASS + 1 and len(key) == 32, "state")
    seed = b"arbolearn-boards-1" + key
    seed += game.to_bytes(4, "little") + turn.to_bytes(4, "little")
    z = integer(seed, sum(p[:PASS]))
    for action, weight in enumerate(p[:PASS]):
        if z < weight:
            return action
        z -= weight
    raise ArithmeticError("invalid draw")
