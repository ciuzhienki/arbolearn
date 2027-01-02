# When Pooling Booking Histories Helps

**Keep the existing defaults.** With 1,792 bids and feedback through capacity alone, W passes all five planned return comparisons. With 224 bids it fails three. The [joint screen](../../../../measurements/samples.md) (`decision.tsv`) passes 9 of 12 mean checks, all five severe-loss checks, and the speed requirement. Under the [protocol](protocol.md) the study stops before validation or blind testing.

For this small model, solve directly when the law is available. With samples alone, first identify what changes the next bid. Exploit a known conditional bid shape if justified. Preserving the current band can be essential when bids persist. More training data cannot fix a missing conditioning variable.

## Results

Each entry is a mean exact policy return over 160 histories under one law. Each history contributes to both nested budgets. O solves the known law. D keeps separate incoming actions. F groups by remaining capacity and current band, W by capacity, and E by date alone. T, B, and X use the same three groupings as F, W, and E with known uniform bid shapes. L fits a linear probability model with the same shape information. N uses the [selected neural control](../../../../measurements/samples.md) (`selection.tsv`). The [full results](../../../../measurements/samples.md) (`policies.tsv`) also include regret, threshold disagreement, and minimum returns.

| Law | Bids | O | D | F | W | E | T | B | X | L | N |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| External | 224 | .459155 | .437810 | .450040 | .454175 | .458570 | .453238 | .455880 | .458778 | .457790 | .454350 |
| External | 1,792 | .459155 | .456713 | .457974 | .458537 | .459074 | .458424 | .458763 | .459104 | .458992 | .457559 |
| Feedback | 224 | .430560 | .406544 | .419585 | .424967 | .423716 | .422982 | .426863 | .423957 | .427469 | .425479 |
| Feedback | 1,792 | .430560 | .427477 | .429120 | .429898 | .424178 | .429524 | .430101 | .424247 | .428704 | .429221 |
| Weak | 224 | .422039 | .395364 | .409054 | .416710 | .412860 | .412829 | .418339 | .412955 | .418190 | .417630 |
| Weak | 1,792 | .422039 | .418410 | .420256 | .421061 | .413011 | .420794 | .421292 | .413100 | .419283 | .420528 |
| Strong | 224 | .398013 | .366315 | .380893 | .386558 | .374174 | .384738 | .388087 | .374433 | .390658 | .385060 |
| Strong | 1,792 | .398013 | .392516 | .395557 | .389755 | .374353 | .396098 | .389975 | .374326 | .391268 | .393279 |

On Feedback with 224 bids, W loses to B, L, and N by 0.001896, 0.002501, and 0.000511. Its approximate lower bounds are −0.002361, −0.003128, and −0.000963 against the required −0.0005. The worst loss is 0.014010 against L. With 1,792 bids W gains 0.000677 against N but still loses 0.000203 against B. It loses to B on 126 of 160 histories at that budget. Passing the allowed margin does not establish superiority. Across budgets W has zero severe losses relative to each primary control. Each corrected upper limit is 3.58%.

With 1,792 bids E beats W on every External history. F beats W on every Strong history. On Strong the direction reverses as the sample grows. W leads F by 0.005666 at 224 bids and trails by 0.005802 at 1,792. The exact structural cost of forgetting the current band in this setting is 0.007810. At 1,792 bids W loses a further 0.000448 from sampling. Under Weak the corresponding losses are 0.000312 and 0.000666. The sample size at which the richer representation pays depends on persistence.

The missing-capacity exercise supplies 168 or 1,344 bids. With 1,344 bids N loses at least 0.025 relative to O in 60, 26, 21, and 51 of the 160 histories under External, Feedback, Weak, and Strong, respectively. J and L have no such losses in these panels. Pooling everything by date can also fail. E has 125 severe losses against O on Strong at 1,344 bids. These are descriptive gaps from the known-law optimum, separate from paired regressions against other fitted methods.

## What the Comparison Measures

The [design](protocol.md) has one task and four laws. A single decision compares the current bid with the marginal price of a slot. W stores only 28 future values. If two histories with the same date and remaining capacity give the same next-bid law, they can share the continuation even if one history accepted and the other rejected. On External the bid law ignores even capacity. E can reuse every observed bid at that date for all four capacities. On Strong the current band also matters. F preserves this information. These groupings are given to the learners. No selector learns conditional independence here.

The [population comparison](../../../../measurements/samples.md) (`population.tsv`) supplies the law to an evaluator for this decomposition alone. It uses X for the limit of E, B for W, and T for F and D. With a balanced bank and exact integration, averaging linear mixtures before computing a backup is equivalent to pooling their bids. Replacing a bid-dependent decision by a single choice at the mean bid would break this equivalence. Structural regret compares the optimum to the exact pooled policy. The remaining signed term compares that policy with fitted W. The signed table error averages 28 predicted continuations within each history before computing uncertainty. The return comparison measures policy regret separately.

The [coverage table](../../../../measurements/samples.md) (`support.tsv`) distinguishes passing a bid to another incoming action from filling a hole in capacity. The first operation leaves the sample for each afterstate unchanged. The audit recreates W and F from the relabeled predecessor paths and requires bitwise equality of the Python values. Under this reassignment 42 of 98 direct continuations lack support. Removing z = 2 leaves 42 of 56 conditional cells. J interpolates, E and X pool available bids, L extends the linear law, and N extrapolates with its network. Its error at two slots can already enter the training label at three. These results assume a balanced generator. They do not establish robustness to unknown behavior or informative censoring.

## Uncertainty

One log is the unit for each paired difference. The [contrasts](../../../../measurements/samples.md) (`contrasts.tsv`) use left minus right and count ties within 1e−10. The [risk table](../../../../measurements/samples.md) (`risks.tsv`) always takes W on the left and counts each history once if a loss reaches 0.025 at either budget. Only the five marked upper bounds and twelve marked means enter the gate. An upper bound from the exact binomial calculation is valid for independent histories. The three-standard-error lower mean is approximate and can miss rare extremes despite replacing one favorable record.

For example, consider a rule gaining 0.0005 with negligible variation on 98.5% of histories and losing 0.1 otherwise. Its mean is −0.0010075. Among 160 independent logs the probability of seeing none of the large losses is about 8.9%. With sufficiently small variation and a standard error above 1e−12, even the single replacement and the separate severe-risk screen can pass. This example concerns the limits of the screen. It comes from a hypothetical distribution.

## Runtime and Storage

The [costs](../../../../measurements/samples.md) (`costs.tsv`) report per-policy medians. Fit includes constructing O with its known probabilities. It can be reused. It always runs first, so its time may include a cold-cache penalty. We rotate the other methods. Wall clocks include the work of fitting, optional averaging, and exporting one table. Each selected fit uses one clock interval through the final update, including any averaging. Mean-vector updates have a separate count. The reported total is the median of the sums. Recording the measured work and exact evaluation are outside those clocks. Queries time 64 band midpoints together. A single query can pay more than one sixty-fourth of this batch. The [ledger](../../../../measurements/samples.md) (`ledger.tsv`) charges simulation once through 32 passes, both observation buffers at both budgets in screening, and all developmental and screening exports. Constructions include O once per screening history to measure it. Reads count visits to observed bids. E makes four evaluations per read. Each analytic solve uses 56 one-band integrals. Neural reads include every repeated visit at a training step. The training loop also computes all 56 model outputs at every step and at each refresh of a delayed target, including its initialization.

Buffer bytes count 56 f64 entries per pass, including missing-capacity placeholders. The full simulated source bank and each materialized buffer are separate. The table sizes omit allocator metadata. N has 81 parameters, two moment vectors, an allocated sum vector even for the last readout, and space for 56 frozen scores. Its forward and gradient workspaces are additional. A learned model exports 56 values once. This is a scalar CPU control, independent of the production backend.

The [resource table](../../../../measurements/samples.md) (`resources.tsv`) separates the Rust subprocess from Python label generation, audit, and analysis. The development analysis includes selection. Per law this costs 14,336 further training draws and 28,672 independent validation draws. Both budgets and all 48 choices share the latter. This amounts to 24 times the raw observation count for one larger fit. It is excluded from the speed gate. A child memory entry is the largest per-child high-water mark seen by its parent process so far. It cannot be summed across jobs. Compression, transfer, and process scheduling affect elapsed time. Development and screening are separate runs of the worker pool.

On Feedback the median fit and export costs in microseconds were 1.96 and 12.72 for W, 0.96 and 2.80 for B, and 1,638 and 2,454 for N. O took 0.96 with no sample collection. Median buffer costs were 0.16 and 0.60 microseconds. Including that buffer, the median paired W to N time ratios were 0.00130 and 0.00543. B has the lower median cost and the higher mean return at both budgets. It receives extra distributional knowledge.

We used two single-threaded workers on [HW1](../../../../measurements/hardware.md) Linux host, one law per worker at a time, and synchronized before screening after all development selections. Rust 1.101.0 used edition 2024, optimization, one code generation unit, and Zig 0.17.1 to link for glibc 2.31. The host ran glibc 2.43 and Python 3.14.4. The [source lock](../../../../measurements/samples.md) (`lock.tsv`) and [seeds](../../../../measurements/samples.md) (`seeds.tsv`) precede collection. Worker contention and timer resolution limit interpretation of individual microseconds.

The collector used 1,204,224 distinct training draws and 114,688 validation draws. The Rust children took 6.60 CPU seconds in total. Collection with in-process checks and selection took 20.93 seconds elapsed. Child elapsed time, labels, verification, and analysis occupy 40.89 of 41.87 available worker seconds. These are wall intervals and do not measure CPU utilization. A separate one-core verification took 34.31 seconds. All 400 neural readouts checked independently on the first histories agreed exactly.

## Reproduction

Run the ordinary tests from the repository root with no observations.

```sh
set -eu
g=crates/bench/compare/compute/history/booking
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/booking-check.XXXXXXXX")
rustc --edition=2024 --test -Dwarnings "$g/worker.rs" -o "$w/check"
"$w/check" --test-threads=1
python3 -BS "$g/test_booking.py"
```

To verify historical evidence, restore the archive first. The command checks each listed hash, regenerates the bid banks, solves every structural estimate independently, and replays the [first-history neural fits](../../../../measurements/samples.md) (`witness.tsv`). Missing files fail the check.

```sh
python3 -BS "$g/review.py" --records "$g/records" > "$w/checked.tsv"
cmp "$g/decision.tsv" "$w/checked.tsv"
```

New training needs only the locked sources and commitments. This check requires the deterministic readouts, selected configurations, and statistics independent of timing to agree. It does not test historical timings or recreate historical compressed bytes. Even a machine-dependent rounding change may break the strict forecast digest.

```sh
rustc --edition=2024 -O -Ccodegen-units=1 -Dwarnings "$g/worker.rs" -o "$w/worker"
python3 -BS "$g/review.py" --worker "$w/worker" --records "$w/fresh" --workers 2 --retrained
```
