"""Two oracle constructions. The caller supplies independent coin flips."""

from fractions import Fraction


def _parameters(t, cap):
    if not isinstance(t, (int, Fraction)) or t <= 0:
        raise ValueError("use a positive integer or Fraction for the penalty")
    if cap is not None and (type(cap) is not int or cap < 0):
        raise ValueError("the optional cap must be a nonnegative integer")
    return Fraction(1, 1 + t)


def lazy(t, prior, reward, coin, *, gates=None):
    """Uncapped requires t >= 1. Finite caps approximate at every t > 0.

    The sampler cannot certify the mean condition for lower penalties.
    Even with t = 1 the uncapped mean cost can be infinite.
    """
    r = _parameters(t, gates)
    if t < 1 and gates is None:
        raise ValueError("supply a finite gate cap for t < 1")
    used = pending = 0
    while True:
        while coin(r):
            if used == gates:
                return prior()
            used += 1
            pending += 1
        action = prior()
        while pending:
            pending -= 1
            if not coin(reward(action)):
                break
        else:
            return action


def _layer(tree, r, prior, reward, coin):
    # None is an unresolved leaf. A tuple stores a gate and its two children.
    # Integers on the task stack are reduction instructions.
    tasks = [tree]
    values = []
    while tasks:
        node = tasks.pop()
        if node is None:
            if coin(r):
                key = int(coin(Fraction(1, 2)))
                hit = int(coin(reward(key)))
                force = hit if key else 1 - hit
                values.append((force, None, None))
            else:
                value = prior()
                if value not in (0, 1):
                    raise ValueError("two actions labelled 0 and 1 required")
                values.append(int(value))
        elif isinstance(node, tuple):
            force, left, right = node
            tasks.extend((force, right, left))
        else:
            right, left = values.pop(), values.pop()
            if left == node or right == node:
                values.append(node)
            elif isinstance(left, int):
                values.append(right)
            elif isinstance(right, int):
                values.append(left)
            else:
                values.append((node, left, right))
    return values.pop()


def binary(t, prior, reward, coin, *, layers=None):
    """Both labels must have positive prior mass. A cap uses fair fallback.

    The callback cannot certify support. Missing labels can make the uncapped sampler run forever. Even valid inputs can be costly.
    """
    r = _parameters(t, layers)
    tree = None
    depth = 0
    while not isinstance(tree, int):
        if depth == layers:
            return int(coin(Fraction(1, 2)))
        tree = _layer(tree, r, prior, reward, coin)
        depth += 1
    return tree
