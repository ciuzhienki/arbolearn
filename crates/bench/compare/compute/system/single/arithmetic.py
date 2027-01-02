"""Replay a scalar binary32 dot product with exact intermediate rational values."""

import json
from fractions import Fraction
from pathlib import Path


def number(bits):
    if type(bits) is not int or not 0 <= bits < 2**32:
        raise ValueError("expected a binary32 word")
    exponent = bits >> 23 & 255
    if exponent == 255:
        raise ValueError("non-finite binary32")
    digits = bits & (2**23 - 1)
    if exponent:
        digits += 2**23
    return (-1 if bits >> 31 else 1) * digits * Fraction(2) ** (max(1, exponent) - 150)


def rounded(x):
    """Nearest with ties to even. An exact zero here represents positive zero."""
    if not x:
        return 0
    value = abs(x)
    power = value.numerator.bit_length() - value.denominator.bit_length()
    power -= value < Fraction(2) ** power
    power = max(-126, power)
    significand = round(value * Fraction(2) ** (23 - power))
    bits = ((power + 126) << 23) + significand
    if bits >= 255 << 23:
        raise ValueError("binary32 overflow")
    return bits | (int(x < 0) << 31)


def add(accumulator, term, sign):
    total = number(accumulator) + term
    if total == 0 and accumulator == 1 << 31 and term == 0:
        return sign
    return rounded(total)


def dot(inputs, weights):
    fused = split = 0
    for x, w in zip(inputs, weights, strict=True):
        term = number(x) * number(w)
        sign = (x ^ w) & (1 << 31)
        fused = add(fused, term, sign)
        split = add(split, number(rounded(term)), sign)
    return fused, split


def example(item):
    fused, split = dot(item["input"], item["matrix"])
    if fused == split or (fused, split) != (item["fused"], item["split"]):
        raise ValueError("invalid rounding witness")
    return f"fused {fused:08x}, split {split:08x}"


if __name__ == "__main__":
    print(example(json.loads(Path(__file__).with_name("example.json").read_text())))
