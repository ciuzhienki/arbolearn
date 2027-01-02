# Updating Route Choices from New Quotes

A dispatcher receives new prices for the first leg of many deliveries. Each order has its own menu of carriers. Sending an order through a carrier can deliver it to either of two transfer hubs. The contracts for onward service remain valid between quotes. A dispatcher may want the best attainable profit alone. A policy audit may also need the expected profit under historical allocations and a policy that penalizes deviations from them. These are separate services.

This is a constructed mechanism test. The inputs are synthetic. The timing screen used only host code. The [protocol](protocol.md) specifies the comparisons and decision criteria. The [bounds](bounds.md) explain which work is unavoidable.

## What Helped

On the two primary shapes, the strongest measured choice for one declared price change per order was to update running totals and cache four winners. On the same new prices sent as a dense message, the fastest tested three-rule service spent 18.1 to 20.4 times as long at width 257 and 7.3 to 7.6 times as long at width 65. The dense implementations only detect changes at row granularity. They could also compare blocks of prices and extract the changed slots. The observed gap leaves room to test that approach.

The [registered comparisons](../../../../measurements/samples.md) (`primary.tsv`) yielded no general recommendation. Across four public keys neither shape met the 10% reduction required for dense fusion. On Spread, the tournament was consistently slower than the winner cache. The [decision table](../../../../measurements/samples.md) (`gates.tsv`) leaves both locality checks unresolved. The first two ratios divide candidate time by the fastest registered alternative for the same input and key. The final column divides the tree ratio on Cluster by that on Spread. Every interaction went in the opposite direction to the hypothesis of at least 1.25. The relative disadvantage of the tree shrank when changes clustered, though the tree still lost to the best alternative on all eight cases.

| Orders × Width | Joint to Faster of Separate and Skip3 on Refresh | Tree to Best Alternative on Spread | Cluster Ratio Divided by Spread Ratio |
| --- | --- | --- | --- |
| 1,024 × 257 | 0.998 to 1.029 | 4.666 to 5.652 | 0.381 to 0.413 |
| 4,096 × 65 | 0.991 to 1.020 | 4.748 to 5.588 | 0.289 to 0.377 |

Skip3 supplied four of the eight dense references. Across all eight comparisons the largest fold difference was smaller than the 1.037 observed on equivalent paths on Spread. That gives a sense of scale on another feed, with no error bound for Refresh. These observations cannot rank the two loop orders reliably. Selecting the fastest competitor in hindsight favors the controls. Four public keys on one host support no population inference.

Here are two direct checks of the comparisons in the complete archive, in [primary key order](../../../../measurements/samples.md) (`primary.tsv`). The first isolates the dense loop order. The second compares the single-rule tree to the best of `max`, `skipmax`, and `maxupdate` under forced winner changes.

| Orders × Width | Joint to Separate on Refresh | Max Tree to Best Alternative on Raise |
| --- | --- | --- |
| 1,024 × 257 | 1.029, 1.016, 1.010, 0.996 | 1.215, 1.241, 1.231, 1.244 |
| 4,096 × 65 | 0.991, 1.004, 1.003, 0.990 | 1.180, 1.207, 1.190, 1.176 |

The following steady service times are microseconds. Each entry is the median across four process medians. Each process uses the last seven of ten successive requests. The [full service matrix](../../../../measurements/samples.md) (`services.tsv`) lists all shapes and methods. A blank means that at least one of the four medians failed the resolution check.

| Orders × Width | Feed | Separate | Joint | Update | Tree | Max Scan | Max Update |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,024 × 257 | Refresh | 989.4 | 998.6 | 1,002.0 | 3,047.0 | 62.9 | 65.0 |
| 1,024 × 257 | Hidden | 999.7 | 1,012.5 | 1,034.6 | 3,076.5 | 62.4 | 81.8 |
| 1,024 × 257 | Spread | 997.3 | 1,004.9 | 50.3 | 256.6 | 54.8 | 19.6 |
| 1,024 × 257 | Cluster | 8.7 | 8.5 | 10.8 | 16.5 | 3.8 | 4.4 |
| 1,024 × 257 | Raise | 983.9 | 1,000.2 | 1,008.0 | 283.6 | 56.6 | 60.2 |
| 4,096 × 65 | Refresh | 1,088.0 | 1,085.1 | 1,101.5 | 3,526.9 | 99.6 | 115.8 |
| 4,096 × 65 | Hidden | 1,104.1 | 1,092.9 | 1,163.7 | 3,399.3 | 99.1 | 150.8 |
| 4,096 × 65 | Spread | 1,096.7 | 1,103.5 | 146.1 | 746.4 | 101.7 | 52.9 |
| 4,096 × 65 | Cluster | 45.1 | 45.1 | 44.6 | 76.2 | 14.7 | 15.0 |
| 4,096 × 65 | Raise | 1,088.5 | 1,089.5 | 1,175.5 | 879.8 | 103.3 | 118.3 |

Only 218 of 40,960 Spread row updates at width 257 required another scan to establish the winners. At width 65 that count rose to 3,224 of 163,840. The corresponding counts for max alone were 159 and 2,381. The update service kept 649,216 and 1,024,000 bytes of state. The trees needed 25,864,192 and 26,386,432 bytes. Preprocessing and all ten measured services together cost 39% to 41% of the fastest alternative at width 257 and 36% to 37% at width 65. Timed operations include validation, maintenance, and full output copies. Ten-call costs include initial network generation and service preparation. They exclude generation of the ten messages. First delivery in the registered comparisons additionally includes production of the first message.

The [additional cost comparisons](../../../../measurements/samples.md) (`costs.tsv`) show two limits to this result.

- Cluster touched only four rows at width 257. Joint scanned those rows in 8.5 microseconds. Maintaining old and new contributions on a nearly complete row raised Update to 10.8 microseconds.
- Raise increased the price of the current max winner in every order and forced the cache to scan every row. The tree then had the lowest steady time for three rules. Including preparation and ten calls, it took 73% to 84% of the fastest alternative at width 257. At width 65 the same accounting gave a loss of 13% to 26%. The single-rule tree also lost to the best max alternative on all eight steady primary-shape stress cases. At 64 orders and width 257 the max tree instead had a median of 2.20 microseconds against 3.40 for the best single-rule alternative. This adverse input gives no estimate of typical winner lifetimes.

These tables exclude the external quote producer from service time. The generator knows its own edits and can supply a complete list. On the two primary shapes the three-rule list service saved 936 to 954 microseconds per request against the fastest tested dense solver on the paired prices. The corresponding max service saved only 41 to 46 microseconds. These differences are break-even allowances only against the tested dense implementations. Within a dense row they do no work to identify changed slots. Adding that ability could greatly reduce or erase the value of an explicit list. On Hidden the max winner cache itself took about 31% and 52% longer than the direct max scan, respectively.

For a repeated dense snapshot at width 257, the full three-rule Update request with row comparisons took 24.5 microseconds. An authoritative Hold cost 2.0 microseconds. At width 65 these times were 64.8 and 17.5 microseconds. A cache still has to deliver every requested answer. The [bounds](bounds.md) distinguish that delivery from reading an input and deciding which scores to recompute.

## Evidence and Precision

The [registered worker](../../../../measurements/samples.md) (`lock.json`) ran on Arm Linux, [HW1](../../../../measurements/hardware.md), logical CPU 2 in a four-CPU virtual machine, with nice 15. The compiler was Rust 1.101.0 with LLVM 23.1.8 and Zig 0.17.1 as the C linker. The supervisor used Python 3.14.4. Other host activity and cache state remain unknown. A development comparison on [HW4](../../../../measurements/hardware.md) and the Arm host found equal output hashes and work counts in 77 processes per architecture. Two additional single-order Hold controls agreed with direct arithmetic on each host. No cross-host timing comparison is intended.

On 30 December 2026 the single campaign completed 1,400 solver and 140 reference processes in 75.475 seconds including 9.889 seconds of file digest and evidence work. Child CPU time totaled 60.995 seconds, including 35.796 seconds for references. Peak child RSS was 124,088 KiB. The complete output and input hashes agreed with the corresponding reference or projection in every process. All 5,557,911,656 generated bytes were checked one file at a time. The three original archive files total 1,851,649 bytes.

All empty interval medians were 80 nanoseconds. The minimum service read 40 nanoseconds. Among solver calls there were 415 zero producer times, 496 zero validation times, and 49 zero encoding times. All were retained. The 1,600-nanosecond resolution rule excluded 407 of 1,400 solver medians from comparisons, including all 280 single-order streams. Among the resolved identical-path checks on Spread, the largest fold difference on either primary shape was 1.037. Small differences on this one host warrant caution.

The [compact reader](brief.py) recomputes the decisions from raw service clocks. It selects each fastest competitor before checking the resolution flags of both times. An unresolved fastest competitor leaves the ratio unresolved. All comparisons in the primary and cost tables cleared the resolution check. The per-key primary ratios and ten-call costs use the registered analysis matrix. The diagnostic costs have no separate hypothesis threshold.

## Exact Model

Use the [fixed-evidence semantics](../factor/semantics.md) with discount one and no prediction votes. Pay the current quote once, regardless of which hub receives the order. Each hub has two equally likely actions under its historical policy. They return b and b + 12s ticks, where b belongs to {0, 2, 4, 6} and s belongs to {0, 1}. The second action supplies an express service when s is one. A forward KL penalty of 12 / ln(2) at the hub gives odds 2 to 1 in favor of express when it earns the bonus.

For a lane that reaches either hub with equal probability, put B = (b₀ + b₁) / 2 and t = s₀ + s₁. The [immutable plan](market.rs) stores B, t, and the positive root prior weight p in one byte. It yields three different continuation values. For a current first-leg quote x, the [root reductions](reduce.rs) use the following scores and weights.

| Rule | Score Q | Weight for the Policy Expectation |
| --- | --- | --- |
| Prior | B + 3t − x | p |
| Max | B + 6t − x | One at the first highest score, zero elsewhere |
| Forward KL | B + 4t − x | p × 2^(Q + 15) |

The penalty uses KL(current policy ‖ prior). The propagated hub value is expected profit under that policy. The penalty affects the choice of policy and does not reduce the reported profit. The forward penalty at the root is 1 / ln(2). Both temperature choices specify exact real numbers for this test. The added 15 cancels on normalization. Each rule returns the unreduced numerator and denominator for expected profit under its policy, the first highest score, and the first largest policy weight. This model needs no exponential function at request time. Neither changing the temperature nor passing its rounded binary64 representation to another solver guarantees the same discrete ties.

A hub with express service has mean bonus six under the prior, twelve under max, and eight under the forward policy. Averaging the two outcomes gives the table. For example, consider scores from an ordinary pair with B = 6, t = 0, p = 2 and price zero, and an express pair with B = 0, t = 2, p = 1 and price one. The prior favors the first action and returns 17/3. Max chooses the second and returns 11. Forward scores are six and seven, yet the prior gives a modal tie. Forward returns 13/2 with the second action best and the first modal.

## Serving Prices

The [stateful service](service.rs) charges both CPU and prospective device implementations for preparing the same static continuation. A change to hub assignments, service payoffs, prices after the first leg, or prior weights invalidates the affected intercepts or weights. Rebuild the plan when those terms change.

- A dense feed supplies one byte per slot. The service validates the entire input before replacing any prices. A comparison cache can reuse whole unchanged rows.
- A sparse feed supplies strictly ordered replacement records with a complete change list. Scan each affected row, repair its [tournament](service.rs) at changed leaves, or update the old sums and scan again when the winner cannot be certified. Every other order reuses its last answer.
- An authoritative unchanged message needs no score evaluation. All paths still deliver a complete host vector. A caller with weaker consistency guarantees needs a full snapshot or a separate way to certify updates.

A missing change can pass the syntax checks and change the correct action. In a two-lane zero-value menu with old prices (0, 0), an update to (2, 3) favors the first lane. Sending only the first replacement leaves (2, 0) and favors the second. A fresh dense message repairs the cached state. This test makes the data dependency explicit.

## Reproduction

Run the ordinary CPU checks offline from the repository root. They use the Rust and Python 3.11 or later standard libraries and no experiment records.

```sh
d=crates/bench/compare/compute/parallel/pricing
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/pricing.XXXXXXXX")
rustc --edition=2024 --test -Dwarnings -O -Coverflow-checks=yes "$d/test_prices.rs" -o "$w/tests"
"$w/tests" --test-threads=1
python3 -BS "$d/test_records.py"
```

The [independent calculation](oracle.rs) expands both hub alternatives with signed 128-bit arithmetic. It checks all 8,192 combinations of the two hub identifiers, prior, and quote against a complementary lane. Other tests exercise the widest menu, largest weight, last-slot winner, complete tie, mixed updates, hidden and declared changes, malformed records, and omitted updates. The generated examples use at most 64 orders. They support the arithmetic and cache contracts. They do not estimate the frequency or cost of these workloads.

For an isolated stream, the full campaign, and the archive format, see the [reproduction guide](reproduce.md).
