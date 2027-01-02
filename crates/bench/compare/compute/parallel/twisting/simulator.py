"""A private simulator state advances eight steps per call. Inputs are integers in units of 1/256."""

from random import Random


def below(bits, threshold):
    """Compare every lane of eight random bit planes to the same unsigned threshold."""
    less = 0
    for plane in bits:
        if threshold & 1:
            less |= ~plane
        else:
            less &= ~plane
        threshold >>= 1
    return less


def simulator(width, retention, accuracy, seed):
    if not all(type(k) is int for k in (width, retention, accuracy)):
        raise ValueError("integer inputs")
    if width < 1 or not 0 <= retention < 256 or not 0 <= accuracy < 256:
        raise ValueError("world")
    full = (1 << width) - 1
    getbits = Random(seed).getrandbits
    active, time = full, 0

    def draw(threshold):
        return below((getbits(width) for _ in range(8)), threshold) & full

    def advance(parents):
        nonlocal active, time
        if time == 32 or (not time and parents is not None):
            raise ValueError("schedule")
        if parents is not None:
            if len(parents) != width or any(i < 0 or i >= width for i in parents):
                raise ValueError("ancestry")
            active = sum(((active >> i) & 1) << j for j, i in enumerate(parents))
        for _ in range(8):
            active &= draw(retention)
        time += 8
        return active if time == 32 else full ^ active ^ draw(accuracy)

    return advance
