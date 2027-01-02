# Stress Tests for the Replay Schedule

Use the [scalar schedule](../compact/protocol.md) without changing the kernels, timer, orders, precision checks, or download. Add three deterministic patterns in the [driver](compare.py). Each uses 32 lanes, two or five planes, both precision modes, a discount of 0.5 and a trace weight of one.

- **Every** places a power of two at each tile head. The exponent grows by 16 per ordinary tile and by 64 per compensated tile. Require every eligible head to fail the check. In the compensated case, require every difference to be in the low word only.
- **Alternate** keeps every second head, with opposite parity on adjacent lanes. Require half the eligible heads to fail.
- **Stagger** moves the only nonzero reward back by 47 steps per lane. Require one marker per lane and more than seven changed heads per lane on average. This case also has a partial last tile.

The first two signals use 2,048 steps and the last uses 4,099. Check all 12 requests, including agreement with the serial result. Report paired median ratios over 12 rounds for all three modes. Flag slowdowns above 10% for diagnosis. These are descriptive engineering checks chosen after the primary analysis. Keep the two earlier decisions and their thresholds intact.
