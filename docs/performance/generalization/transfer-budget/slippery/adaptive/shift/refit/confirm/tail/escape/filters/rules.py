"""Apply either restriction to a pair of complete policies."""


def require_fall(original, proposed, fall_masks):
    return "".join(
        b if a != b and int(mask, 16) & (1 << int(a)) else a
        for a, b, mask in zip(original, proposed, fall_masks, strict=True)
    )


def sufficient_variation(disagreements):
    if not 0 <= disagreements <= 1184:
        raise ValueError("calibration count")
    return 6 * disagreements >= 1184
