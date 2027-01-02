"""Two reductions of an eager packet. Neither uses the action values or the prior."""


def products(attempts, returns):
    """Only positive lengths can be permuted. Keep any zero at the end."""
    values = iter(returns)
    missing = object()
    groups = []
    final = ()
    for trial in attempts:
        if final or type(trial.count) is not int or trial.count < 0:
            raise ValueError("invalid length or position of zero")
        if trial.count == 0:
            final = (trial.action,)
            continue
        weight = 1
        for _ in range(trial.count):
            x = next(values, None)
            if x is None or not 0 <= x <= 1:
                raise ValueError("invalid or missing return")
            weight *= x
        groups.append((trial.action, weight))
    if next(values, missing) is not missing:
        raise ValueError("extra return")
    return groups, final


def finish(masses, remaining, final):
    if final:
        masses.append((final[0], remaining))
        remaining = 0
    return tuple(masses), remaining


def ends(attempts, returns):
    """Average first and last successes. Combine both contributions in input order."""
    groups, final = products(attempts, returns)
    masses = []
    tail = 1
    for label, weight in groups:
        masses.append((label, tail * weight))
        tail *= 1 - weight
    suffix = 1
    for i in reversed(range(len(groups))):
        label, weight = groups[i]
        masses[i] = (label, (masses[i][1] + weight * suffix) / 2)
        suffix *= 1 - weight
    return finish(masses, tail, final)


def share(attempts, returns, ticket):
    """A single independent ticket suffices for a fractional product."""
    groups, final = products(attempts, returns)
    kept = []
    for label, weight in groups:
        if 0 < weight < 1:
            u = ticket()
            if not 0 <= u < 1:
                raise ValueError("invalid ticket")
            if u >= weight:
                continue
        if weight:
            kept.append(label)
    if kept:
        return tuple((label, 1 / len(kept)) for label in kept), 0
    return finish([], 1, final)
