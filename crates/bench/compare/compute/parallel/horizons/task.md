# Forecasts for Two-State Control

## Common Interface

The [generator](generator.rs) builds a finite, fully observed stochastic model from a family, a 64-bit label, a horizon H, and a penalty λ. It uses no data files or solver outputs. All competitors receive the same deterministic forecast, including the probabilities of both outcomes. Future state realizations remain unknown. These synthetic tasks test planning with a known model. They do not test learning a transition law.

Use H in {128, 512, 2,048} and λ in {1/4, 1/64}. The output is H pairs of [rows](../chains/serial.rs) in chronological order, two terminal payoffs, and the initial probability of state one. The two states and actions are numbered zero and one. The action precedes a random transition. Receive the specified reward once and the terminal payoff once after H moves, with unit discount. For a row, p gives the prior mass on action one and q gives the probability of reaching state one under each action. All actions and both outcomes have strictly positive mass.

Keep λ fixed across the chain in reward units. Form two scores from continuation values V. Use the [raw expectation](../duality/reference.md) R.

```text
Q(a) = r(a) + V(0) + q(a) × (V(1) − V(0))
π    = argmax_y [y·Q − λ KL(prior || y)]
R    = π·Q
```

The penalty affects the local policy. Propagate R without subtracting the penalty. Weight initial returns by the supplied state probabilities. Reporting the greedy score action or the most probable action requires separate evaluation if either replaces π during execution.

## Integer Forecasts

Let W(i, k) be a word for stream i and block k. All operations below are unsigned and wrap at 64 bits. Bit zero is the least significant. Use inclusive bit ranges.

```text
mix(x)
    x = (x XOR (x >> 30)) × 0xbf58476d1ce4e5b9
    x = (x XOR (x >> 27)) × 0x94d049bb133111eb
    return x XOR (x >> 31)

W(i, k) = mix(seed XOR mix(0x9e3779b97f4a7c15 + 16k + i))
```

At time t starting at zero, the tariff u from stream i is the four-bit field starting at bit 4(t mod 16) of W(i, floor(t/16)). In each public family the low four bits of 128 times the state-zero reward difference r(0) − r(1) recover u. The first 16 such differences recover the entire first tariff word. The odd multipliers and xor shifts are invertible, so distinct seeds necessarily change a decision-relevant cost sequence. This proves distinctness, with no assumption of independence between steps.

## Family 0. Preventive Maintenance

State one denotes working equipment. Either defer service or pay for an intervention. On failed equipment it expedites recovery. On working equipment it reduces the probability of failure. Each intervention costs money even if the state stays unchanged. The prior assigns little mass to intervention.

Use W(0, 0) bits 0 through 1 for wear w, 2 through 6 for phase f, and 7 through 10 for z. The initial working probability is (48 + z)/64. Terminal payoffs are (−1/2, 1/2). Form k = floor((t + f)/32). Read the three low two-bit fields of W(2, k) in order as b, crew c, and fee class j. Set load L = 4(k mod 2) + b, service surcharge F = 32j + u using tariff stream 1, loss D = 32 + 4L, and income I = 96 + 10L. The table gives integer numerators.

| State | Prior × 64 | Rewards × 128 | Next State One × 1,024 |
| --- | ---: | --- | --- |
| Failed | 4 + 2c | (−D, −D − 96 − F) | (2 + c, 12 + 4c + 3w) |
| Working | 1 + w | (I, I − 32 − F) | (1,024 − 5 − w − 3L, 1,024 − 3 − L) |

For any action pair the working row's probability of working next exceeds the failed row's by at least 962/1,024. This allows persistent effects even as load alternates. Compare the full forecast with immediate rewards alone. A reversal requires the continuation advantage of working times the change in its probability to exceed the service cost. Check separately on failed and working equipment and near the horizon. Few reversals would weaken evidence about choices under delayed benefits.

## Family 1. Capacity Commitment

State one means that capacity is available this period. Requesting availability from state zero incurs a start fee. Requesting shutdown from state one incurs a stop fee. Current output depends on the current state, with a random delay before the request takes effect. External reserve and outage shocks leave both outcomes possible.

Use W(4, 0) bits 0 through 1 for size s. Set block length B to four plus bits 2 through 4, phase f to bits 5 through 12 modulo B, and initial availability to (16 + bits 13 through 17)/64. This phase rule can give slightly unequal frequencies. Terminal payoffs are (0, −(32 + 8s)/128) for closing costs. Form k = floor((t + f)/B). Read three low two-bit fields of W(6, k) as b, shock a, and ramp class j. Demand is D = 4(k mod 2) + b. Price z occupies bits 0 through 3 of W(7, floor(t/4)). Set margin M = 32D − 120 + z, ramp term C = 4j, and use tariff stream 5.

| State | Prior × 64 | Rewards × 128 | Next State One × 64 |
| --- | ---: | --- | --- |
| Off | 16 | (0, −96 − 32s − u) | (1 + a, 12 + C) |
| On | 48 | (M − 48 − 8s − u, M) | (48 − C, 63 − a) |

The margin alternates sign by block. The immediate advantage of requesting availability has opposite signs across states. Check whether choices change ahead of sign changes, including decisions to incur a cost before the next block. A shorter effective memory than in maintenance is plausible. The probability of future availability can differ by as little as 12/64 between states under different requests. Frequency of reversals, policy improvement, approximation error, and runtime are separate questions.

## Partition and Commitments

Use labels 0 through 31 for development on families 0 and 1. Reserve a separate ordered list for validation on those families and another for the final blind comparison on all three families. Only the final comparison may use family 2. Freeze any prefix lengths and the evaluation protocol before opening the corresponding list. A label is the experimental unit. Use the same label across families, penalties, and horizons within a split. The shorter forecasts are exact prefixes at a fixed penalty. Changing λ leaves physical data unchanged. Cluster by label even if only one setting is of interest.

Each reserved list contains 2,048 decimal unsigned 64-bit labels in ASCII, one per line with LF including the final line. The one-time preparation read eight bytes of operating system entropy per candidate as a little-endian integer. It rejected public and previously accepted labels across both lists. No model or outcome entered that step. The generator itself consumes only its four inputs. Verify exact file bytes against the SHA-256 commitments before use. The third family's source and specification remain sealed through validation.

```text
7bb532f45d1d424c1233dcd246c294fee18f37a25e4da2ccbddef1e9326b0e9c  validation.txt
913de23af1c3224c911e9ae1f986568bc9659b4c6231a039ca01a75b78172e28  blind.txt
1108ebdcc580dc12aa5b2f9e484e4eb5a268fdc063b81f4ca7a1c281d75c9190  holdout.rs
9630a7f9ac58742e45e194f97c1ae72591a726453742a91b18e83d82d9b4c047  held.md
```

## Input Checks Only

At label zero and time zero, maintenance has wear 3, load 0, crew 3, and surcharge 104. The failed row pays (−32, −232)/128 and recovers with probabilities (5, 33)/1,024. Capacity has size 0, ramp term 12, tariff 10, and margin −119. The on row pays (−177, −119)/128 with next availability (36, 63)/64.

From the repository root, use a Rust compiler supporting edition 2024. These tests check input rows, distinct costs, domains, and prefixes. They do not run the serial policy solver.

```sh
mkdir -p archives/lab
work=$(mktemp -d archives/lab/horizons.XXXXXXXX)
rustc --edition=2024 --test -Dwarnings -o "$work/check" - <<'RS'
#[path="crates/bench/compare/compute/parallel/chains/serial.rs"] pub mod serial;
#[path="crates/bench/compare/compute/parallel/horizons/generator.rs"] pub mod generator;
RS
"$work/check" --test-threads=1 generator::tests::
```
