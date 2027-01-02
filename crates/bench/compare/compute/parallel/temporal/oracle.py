"""High precision backward induction on the complete two-state model."""

from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

# Transition numerators in state order and then action order.
_TRANSITIONS = {
    "Reset": (16, 32, 32, 48),
    "Stay": (0, 1, 63, 64),
    "Flip": (64, 63, 1, 0),
    "Wait": (0, 0, 0, 64),
    "Switch": (0, 64, 64, 0),
}


def _decision(q0, q1, prior, inverse):
    """Solve the first-order condition for the probability of the worse action."""
    gap = q1 - q0
    if not gap:
        return q0, prior, gap
    # For d = |gap| / penalty the worse action has mass x with x+d*x*(1-x)=p.
    p = prior if gap < 0 else 1 - prior
    d = abs(gap) * inverse
    root = ((1 - d) ** 2 + 4 * d * (1 - p)).sqrt()
    x = 2 * p / (1 + d + root)
    probability = x if gap < 0 else 1 - x
    # Only the expectation before the penalty enters earlier scores.
    raw = (1 - probability) * q0 + probability * q1
    return raw, probability, gap


def solve(family: str, horizon: int, inverse: int):
    """Return (raw value, policy on action one, signed gap) by time and state."""
    if type(family) is not str or family not in _TRANSITIONS:
        raise ValueError("unknown family")
    if type(horizon) is not int or not 1 <= horizon <= 2048:
        raise ValueError("expected 1 to 2048 decisions")
    allowed = (4, 64, 4096, 4 * horizon) if family == "Wait" else (4, 64, 4096)
    if type(inverse) is not int or inverse not in allowed:
        raise ValueError("unknown inverse penalty")

    with localcontext(Context(prec=90, rounding=ROUND_HALF_EVEN)):
        transitions = tuple(Decimal(v) / 64 for v in _TRANSITIONS[family])
        cost = -Decimal(1) / (4 * horizon)
        left, right = Decimal(0), Decimal(1)
        history = []
        for t in reversed(range(horizon)):
            states = []
            if family == "Switch":
                sign = 1 if (t // 17) % 2 == 0 else -1
                bonus = Decimal(sign) / 16 + Decimal((13 * t) % 11 - 5) / 256
            for s in range(2):
                uniform = family in ("Wait", "Switch")
                prior = Decimal(4 if uniform else (5 * t + 3 * s) % 7 + 1) / 8
                scores = []
                for action in range(2):
                    row = 2 * s + action
                    if family == "Wait":
                        reward = cost if row == 3 else Decimal(0)
                    elif family == "Switch":
                        reward = s * bonus - Decimal(action) / 2
                    else:
                        reward = Decimal((17 * t + 11 * s + 7 * action) % 23 - 11) / 16
                    u = transitions[row]
                    scores.append((1 - u) * left + u * right + reward)
                states.append(_decision(*scores, prior, inverse))
            left, right = (state[0] for state in states)
            history.append(tuple(tuple(map(float, state)) for state in states))
        history.reverse()
        return history
