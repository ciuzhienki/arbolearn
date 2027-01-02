# Matching the Serial Device Recurrence

The two kernels in [repair.cu](repair.cu) share the N8 prediction. Each chain has 2,048 steps and 256 blocks of eight. The prior initializes the boundaries, then four Newton rounds update them. Both kernels evaluate each block from its predicted input. They differ in how they repair the remaining mismatches.

## Boundary Certificate

Let `x[j]` be the right input of block j and `y[j]` its output on the left. The last input always equals the supplied terminal difference. The [input checker](../blocks/host/layout.rs) requires strictly positive prices and prior probabilities between 2⁻²⁰ and 1−2⁻²⁰. At a zero prior the Newton derivative can have a zero denominator at the switch. That case is outside the contract. Disable implicit contraction of products with additions and keep explicit fused operations. With finite inputs and intermediates, identical binary64 operations, and fixed rounding, each block is a deterministic function of that one input. The common payoff offset affects neither the difference nor the policy.

Mark j dirty if `x[j]` differs in bits from `y[j+1]`. Compare the operands, including signed zeros. When no bit differs, backward induction from the terminal proves equality of every boundary, local gap, and probability with the [serial device recurrence](../blocks/kernel/serial.cu).

- **Direct** starts at the rightmost dirty boundary. Its right neighbor is exact. Recompute the block if its input changed. If its output changes and j is positive, inspect the immediate predecessor even if it was clean. Otherwise jump to the next lower dirty bit. All skipped blocks keep their original inputs. Each visit extends the verified suffix and the index decreases strictly.
- **Sparse** first runs up to three simultaneous rounds while at least two boundaries are dirty. Read all right outputs before updating any block. After the round, every input equals the previous output on its right. Thus only the predecessor of a changed block can become dirty. The rightmost dirty index decreases by at least one each round. A singleton has no remaining width for parallel correction. Direct completes the remaining prefix, including any newly dirty blocks.

The final common offset must follow the original addition order. Save the reward and `u = fma(next, x, left.shift)` at each step. One lane computes `c = (c + reward) + u` backward from the terminal payoff. The lanes then emit c and `c + delta`. For example, adding 2⁻⁵³ eight times to one rounds to one each time. Summing the eight increments first changes the answer. Matching the device arithmetic still permits differences from a compensated CPU solver.

## Why Three Rounds Can Fail

Set terminal difference one, price one, and both priors to 1/2. After time zero, both actions in state zero earn zero and stay there. Both actions in state one earn `a = 1/2 + 2^-53` and reach state one with probability 1/2. At time zero set both action gaps to `x − 1`.

The real block slope is only 1/256. Yet `fma(0.5, x, a)` fixes both 1 and `2a` under round-to-nearest with ties to even. The test checks that N8 predicts `2a` for indices 0 through 250 and one thereafter. The only dirty boundary is 250. Simultaneous neighbor replacement moves that boundary left exactly once per round. It takes 251 rounds to recover the serial tie at the root. Both kernels use direct completion for this case.

## Offline Check

Run in this directory on Linux with a C++17 compiler and FMA. The test reuses the one-thread lane scheduler before the existing simulator's command dispatch. Warp exchanges emulate ballots. Shared flags emulate a block count. The check poisons destinations and compares all six fields and three boundary columns byte for byte at batch sizes 1 and 32. It also checks diagnostic counts. Actual device compilation, races, and speed need separate checks.

```sh
set -eu
k=../blocks/kernel
work=$(mktemp -d)
sed '/^#define ENTRY/,$d' "$k/block_sim.cpp" > "$work/host.hpp"
g++ -std=c++17 -O2 -ffp-contract=off -mfma -Wall -Wextra -Werror \
    -Wno-unknown-pragmas -I"$work" -I"$k" test_repair.cpp -o "$work/test"
"$work/test"
```
