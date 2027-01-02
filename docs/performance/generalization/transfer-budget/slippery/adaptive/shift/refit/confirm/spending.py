"""Select a readout before any local search, from observed setup counts only."""


def use_probes(disagreements, cap):
    if not 0 <= disagreements <= 1184 or cap not in (96, 768):
        raise ValueError("invalid calibration count or cap")
    return disagreements > (18 if cap == 96 else 0)
