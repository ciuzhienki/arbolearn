# Check Each Discovery Order

The [test](test_tickets.py) solves an absorbing Markov chain with rational arithmetic. Each state records lists left, labels discovered, pilot size, and the pending outside label. Every ticket of label i gives two branches of probability `p_i s` and `p_i (1−s)`. Discovering an unexpected label or finishing too soon gives zero probability of the requested order.

In the last list a pilot hit leaves the pending label unchanged. A new outside ticket triggers the [anchor release](../../gradients/bounded/proof.md) for the previous outside ticket. At the final stop, release the remaining mass on the pending ticket or use the pilot mean if there was none.

Solve jointly for the probability P of completing the order and the payoff V weighted by that event. A branch with probability w, immediate payoff e, and retained mass r contributes `w P_next` to P and `w (e P_next + r V_next)` to V. This accounts for arbitrary repeats without a ticket cutoff.

The test compares P and V/P with the [discovery algorithm](../order.md) on every possible order of seven synthetic menus. It also checks total probability, the unconditional posterior payoff, and the range of paid scores.

```sh
python3 -BS -m unittest discover -s crates/bench/compare/compute/parallel/conditioning/verification
```
