# Allocation with a private bit

Run two new panels of 256 seeds starting at 2677001 and 2787001. For each seed evaluate both orientations of the 80/20 prior. Keep the same three search streams, outcome payoffs, empirical mixed policies and information keys as the [generalization game](../../../../../examples/generalization/games.rs). The guesser has a single public history. The reporter conditions on the true bit. Every simulation takes one transition.

Fix the total at 96 transitions. Assign 32/32/32, 64/16/16, 16/40/40 or 32/48/16 to the public guesser and the common and rare reporting states respectively. For each allocation repeat the public search with a uniform belief, holding the reporter and the actual 80/20 distribution fixed. Record integer action counts, budgets and both expected payoffs. Compare the guesses against an honest reporter too.

Integrate both bits and both mixed policies exactly. For each fixed reporter compare the best public response with the best response allowed to see the bit. Keep this information gap separate from the gap between the public optimum and the searched policy. Decompose each change from 32/32/32 by crossing the two public strategies with the two reporters and averaging the effects over the two fixed opponents.

Average orientations within each seed. Report paired means, standard errors and strict wins, ties and losses across seeds, for both panels. Do not select a new default from these comparisons.
