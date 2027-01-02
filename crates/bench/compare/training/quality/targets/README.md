# Target Refresh and Policy Quality

**Freezing the target network reduced some numerical differences and hurt policy quality.** On CliffWalking the maximum gap between Rust and native JAX action values fell from 3.69 to 0.457. All six seeds still exceeded tolerance. Mean return across live states fell on every Rust seed. Each of the three implementations reached the goal on one seed with ordinary DQN, none with frozen targets, and all six with optimal labels.

Fixed optimal labels also exposed two different problems. On CliffWalking all 100 action differences between Rust and the two JAX variants involved ties for the best stored label. Returns agreed. On inventory all three implementations chose identical actions, yet five of six seeds missed the optimal mean return.

## Intervention

The [protocol](protocol.md) follows up a policy disagreement in the [long replay](../README.md). It reuses six seeds per task, 8501 through 8506. These paired observations give no independent estimate for new tasks or seeds.

- **DQN** copies the online network into the target network after every seventh update.
- **Frozen** uses the initial network for every bootstrap. The only copy follows update 1,024, after the last loss. Sampled successors and rewards still affect the labels.
- **Oracle** uses [optimal action values](../../../../../burn/bench/q_control/problem.rs) computed from the known model and rounded to f32. The sampled state and action still select the training example. The label no longer depends on the sampled outcome or learned predictions. The target network still refreshes but supplies no labels. This comparison requires privileged information.

**Protocol correction.** The Oracle description says squared loss. Both [Rust](../../../../../burn/src/dqn/_returns.rs) and [JAX](../../control_jax.py) used mean Huber loss with threshold one in every condition. This loss is quadratic for absolute errors up to one and linear above one.

The [collector](collect.py) reuses the [long replay worker](../run.py). Each condition starts from the same model and follows the same sampled rows, legal action order, learning rate, and group boundaries. Rust runs first. Native uses JAX powers for Adam and a counter for target refresh. Controls uses the matching [f32 schedule](../../control_groups.py). The schedule changes both the arithmetic and what the compiler sees.

## Policy Quality

Each cell gives **start return / mean return / Q RMSE** averaged over six seeds. The evaluator computes discounted returns for 256 decisions at discount 0.95 on the exact model. The mean covers all live states. The Q error uses all legal actions and f64 value iteration. Goals count CliffWalking starts reaching the goal for Rust / Native / Controls.

| Task | Targets | Rust | Native | Controls | Goals |
| --- | --- | ---: | ---: | ---: | ---: |
| lake | DQN | 0.088766 / 0.242781 / 0.0604113 | 0.088766 / 0.242781 / 0.0604113 | 0.088766 / 0.242781 / 0.0604113 | - |
| lake | Frozen | 0.094521 / 0.204856 / 0.156961 | 0.094521 / 0.204856 / 0.156961 | 0.094521 / 0.204856 / 0.156961 | - |
| lake | Oracle | 0.180472 / 0.298917 / 2.81729e-08 | 0.180472 / 0.298917 / 1.70698e-08 | 0.180472 / 0.298917 / 1.55257e-08 | - |
| inventory | DQN | 10.4107 / 9.83974 / 6.12472 | 10.4107 / 9.83974 / 6.12476 | 10.4107 / 9.83974 / 6.12472 | - |
| inventory | Frozen | 7.94477 / 7.39773 / 10.3838 | 7.94477 / 7.39773 / 10.3838 | 7.94477 / 7.39773 / 10.3838 | - |
| inventory | Oracle | 11.393 / 10.8107 / 0.0955032 | 11.393 / 10.8107 / 0.0955026 | 11.393 / 10.8107 / 0.0955033 | - |
| cliff | DQN | -18.4557 / -10.3798 / 0.9651 | -18.2888 / -11.2669 / 1.05366 | -18.4557 / -10.7143 / 0.927494 | 1 / 1 / 1 |
| cliff | Frozen | -20 / -20 / 6.77394 | -20 / -19.6745 / 6.78302 | -20 / -20 / 6.77842 | 0 / 0 / 0 |
| cliff | Oracle | -9.73316 / -6.25693 / 1.97891e-05 | -9.73316 / -6.25693 / 0.000115883 | -9.73316 / -6.25693 / 2.55265e-05 | 6 / 6 / 6 |

The next table compares Rust results on matching seeds. Each entry gives the median change from ordinary DQN and the observed range in brackets. Larger returns and smaller Q errors are better. The last two columns count lower / higher returns, omitting ties. On FrozenLake the mean of the six start returns rose under Frozen, but the paired median change was negative. On inventory, freezing the targets reduced mean return on five seeds.

| Task | Targets | Start | Mean | Q RMSE | Start Changes | Mean Changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lake | Frozen | -0.007071 [-0.1018, 0.1784] | -0.04527 [-0.1281, 0.07479] | 0.09043 [0.04102, 0.1584] | 3 / 2 | 5 / 1 |
| lake | Oracle | 0.06178 [0.02929, 0.1805] | 0.05868 [0.01074, 0.1016] | -0.05922 [-0.08901, -0.03385] | 0 / 6 | 0 / 6 |
| inventory | Frozen | -1.48 [-9.082, 0.2825] | -1.302 [-9.136, 0.1436] | 4.312 [-0.3346, 7.87] | 5 / 1 | 5 / 1 |
| inventory | Oracle | 1.079 [-0.02094, 2.044] | 1.28 [-0.02072, 1.724] | -5.91 [-10.64, -2.329] | 1 / 4 | 1 / 4 |
| cliff | Frozen | 0 [-9.266, 0] | -10.03 [-12.81, -5.852] | 5.915 [5.225, 6.255] | 1 / 0 | 6 / 0 |
| cliff | Oracle | 10.27 [1.001, 10.27] | 3.712 [0.9326, 7.891] | -0.8286 [-1.573, -0.5519] | 0 / 6 | 0 / 6 |

### Where Fixed Labels Still Gave a Poor Policy

The table lists every state where any Oracle learner selected an action below the maximum stored f32 label. Best follows the recorded order among maximizing actions. Target gaps are the best label minus the label of each chosen action, in Rust / Native / Controls order. On inventory seed 8504 the Rust Q RMSE fell by 3.92 from DQN, yet the start return fell by 0.02094. At zero stock all three learners ordered four units when the best order was three.

| Task | Seed | State | Best | Rust | Native | Controls | Target Gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| inventory | 8501 | 0 | 3 | 2 | 2 | 2 | 0.12976 / 0.12976 / 0.12976 |
| inventory | 8502 | 0 | 3 | 4 | 4 | 4 | 0.0337877 / 0.0337877 / 0.0337877 |
| inventory | 8504 | 0 | 3 | 4 | 4 | 4 | 0.0337877 / 0.0337877 / 0.0337877 |
| inventory | 8505 | 0 | 3 | 4 | 4 | 4 | 0.0337877 / 0.0337877 / 0.0337877 |
| inventory | 8505 | 2 | 0 | 1 | 1 | 1 | 0.070241 / 0.070241 / 0.070241 |
| inventory | 8506 | 2 | 0 | 1 | 1 | 1 | 0.070241 / 0.070241 / 0.070241 |

## Before the First Refresh

The reader matches the complete replay digest, the 64-batch prefix digest, initial predictions, initial weights, legal actions, and optimal labels across all three conditions. It also checks that the final Frozen online and target network digests match on every backend.

All 378 pre-update losses in the first seven steps of Frozen matched ordinary DQN within tolerance on the same backend. Rust matched bit for bit on all 18 task and seed pairs. Each JAX variant had five pairs with a bit difference. This table retains all ten. The largest gap was below 4.77 × 10⁻⁷. A difference at step one precedes any optimizer update, so later divergence cannot be attributed solely to refreshed targets.

| Task | Seed | Model | First Bit Change | Peak Loss Gap | Outside |
| --- | --- | ---: | ---: | ---: | ---: |
| inventory | 8501 | Native | 1 | 1.1921e-07 | 0 |
| inventory | 8501 | Controls | 1 | 1.1921e-07 | 0 |
| inventory | 8502 | Native | 2 | 1.4901e-08 | 0 |
| inventory | 8502 | Controls | 2 | 1.4901e-08 | 0 |
| inventory | 8503 | Controls | 5 | 1.4901e-08 | 0 |
| inventory | 8504 | Native | 3 | 1.1921e-07 | 0 |
| inventory | 8504 | Controls | 3 | 1.1921e-07 | 0 |
| inventory | 8506 | Native | 1 | 1.1921e-07 | 0 |
| inventory | 8506 | Controls | 1 | 1.1921e-07 | 0 |
| cliff | 8503 | Native | 4 | 4.7684e-07 | 0 |

## Numerical Agreement

The tolerance is `5e-6 + 5e-5 * abs(reference)`. The JAX variant supplies the reference below. The prefix check above uses ordinary DQN as its reference. Failures count seeds with any value outside tolerance. First Loss by Seed gives the first failing pre-update loss number in ascending seed order. A single `none` means no loss failed on any seed. Losses, Q, Online, and Target report the number of scalar failures / maximum absolute gap. Q and both networks are final snapshots. Actions count changed state decisions / seeds affected.

| Task | Targets | JAX | Failures | First Loss by Seed | Losses | Q | Online | Target | Actions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lake | DQN | Native | 0 | none | 0 / 1.12e-07 | 0 / 2.38e-07 | 0 / 1.76e-06 | 0 / 1.76e-06 | 0 / 0 |
| lake | DQN | Controls | 0 | none | 0 / 1.49e-08 | 0 / 1.19e-07 | 0 / 3.87e-07 | 0 / 3.87e-07 | 0 / 0 |
| lake | Frozen | Native | 0 | none | 0 / 9.69e-08 | 0 / 2.38e-07 | 0 / 1.16e-06 | 0 / 1.16e-06 | 0 / 0 |
| lake | Frozen | Controls | 0 | none | 0 / 7.45e-09 | 0 / 8.94e-08 | 0 / 2.83e-07 | 0 / 2.83e-07 | 0 / 0 |
| lake | Oracle | Native | 0 | none | 0 / 1.68e-07 | 0 / 1.19e-07 | 0 / 8.2e-07 | 0 / 8.2e-07 | 2 / 2 |
| lake | Oracle | Controls | 0 | none | 0 / 7.45e-09 | 0 / 1.19e-07 | 0 / 4.03e-07 | 0 / 4.02e-07 | 1 / 1 |
| inventory | DQN | Native | 3 | 496 none 534 none 609 none | 4 / 4.43e-05 | 0 / 9.54e-05 | 0 / 4.71e-06 | 0 / 4.68e-06 | 0 / 0 |
| inventory | DQN | Controls | 0 | none | 0 / 1.57e-05 | 0 / 1.72e-05 | 0 / 1.43e-06 | 0 / 1.43e-06 | 0 / 0 |
| inventory | Frozen | Native | 0 | none | 0 / 5.84e-06 | 0 / 2.86e-06 | 0 / 2.15e-06 | 0 / 2.15e-06 | 0 / 0 |
| inventory | Frozen | Controls | 0 | none | 0 / 4.77e-07 | 0 / 3.58e-07 | 0 / 3.13e-07 | 0 / 3.13e-07 | 0 / 0 |
| inventory | Oracle | Native | 6 | 210 201 234 194 196 204 | 164 / 0.000103 | 0 / 6.68e-06 | 1 / 1.35e-05 | 1 / 1.35e-05 | 0 / 0 |
| inventory | Oracle | Controls | 0 | none | 0 / 3.1e-06 | 0 / 5.72e-06 | 0 / 1.06e-06 | 0 / 1.06e-06 | 0 / 0 |
| cliff | DQN | Native | 6 | 162 190 155 176 152 197 | 5024 / 0.22 | 888 / 3.69 | 37562 / 1.37 | 37568 / 1.38 | 93 / 6 |
| cliff | DQN | Controls | 6 | 400 263 671 477 164 256 | 3746 / 0.188 | 868 / 1.85 | 36795 / 0.811 | 36736 / 0.815 | 49 / 5 |
| cliff | Frozen | Native | 6 | 155 184 146 120 144 146 | 4636 / 0.0167 | 863 / 0.457 | 39754 / 0.768 | 39754 / 0.768 | 50 / 6 |
| cliff | Frozen | Controls | 6 | 159 205 531 166 174 265 | 3783 / 0.0229 | 878 / 0.321 | 39083 / 0.62 | 39083 / 0.62 | 44 / 6 |
| cliff | Oracle | Native | 6 | 211 227 261 165 240 202 | 1934 / 0.0191 | 32 / 0.00217 | 36708 / 1.04 | 36709 / 1.04 | 55 / 6 |
| cliff | Oracle | Controls | 6 | 234 none 232 278 255 none | 1124 / 0.0246 | 0 / 0.000144 | 25109 / 0.555 | 25110 / 0.555 | 45 / 5 |

On inventory, freezing eliminated the three native JAX discrepancies. Optimal labels produced six native failures, all of which disappeared under Controls. Fixed labels can therefore produce numerical drift without moving bootstrap targets or noise from sampled outcomes. On CliffWalking with Oracle labels, Controls kept every final Q value within tolerance. Network parameters still differed beyond tolerance on all six seeds. Seeds 8502 and 8506 passed every loss check in that comparison.

The next table pairs each intervention with DQN for the same JAX variant. Cells count disagreements that disappeared / newly appeared. Numerical covers any failed field. Policy covers any changed greedy action. For example, the number of affected CliffWalking policies with Controls stayed at five under Oracle, but one seed entered and another left.

| Task | Targets | JAX | Numerical | Policy |
| --- | --- | ---: | ---: | ---: |
| lake | Frozen | Native | 0 / 0 | 0 / 0 |
| lake | Frozen | Controls | 0 / 0 | 0 / 0 |
| lake | Oracle | Native | 0 / 0 | 0 / 2 |
| lake | Oracle | Controls | 0 / 0 | 0 / 1 |
| inventory | Frozen | Native | 3 / 0 | 0 / 0 |
| inventory | Frozen | Controls | 0 / 0 | 0 / 0 |
| inventory | Oracle | Native | 0 / 3 | 0 / 0 |
| inventory | Oracle | Controls | 0 / 0 | 0 / 0 |
| cliff | Frozen | Native | 0 / 0 | 0 / 0 |
| cliff | Frozen | Controls | 0 / 0 | 0 / 1 |
| cliff | Oracle | Native | 0 / 0 | 0 / 0 |
| cliff | Oracle | Controls | 0 / 0 | 1 / 1 |

The results support target feedback as a possible amplifier. Freezing also changes the values being learned. Replacing sampled labels with optimal labels changes both their noise and their expected value. Neither intervention isolates the effect of noise, a single optimizer operation, or the source of a rounding difference.

## Every Policy Disagreement

The table retains every seed with a greedy action difference between Rust and the indicated JAX variant. Tied Best counts cases where both selected actions maximize the stored f32 labels. Changes in start return, mean return, and Q RMSE are Rust minus JAX. On CliffWalking under DQN, native JAX reached the goal on seed 8506 and Rust reached it on 8503. Their equal success counts hide both differences.

| Task | Targets | JAX | Seed | Actions | Tied Best | Start | Mean | Q RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lake | Oracle | Native | 8501 | 1 | 1 | +0 | +0 | +1.88505e-08 |
| lake | Oracle | Native | 8506 | 1 | 1 | +0 | +0 | +1.8571e-08 |
| lake | Oracle | Controls | 8506 | 1 | 1 | +0 | +0 | +1.24377e-08 |
| cliff | DQN | Native | 8501 | 12 | 7 | +0 | +0.358605 | -0.097907 |
| cliff | DQN | Native | 8502 | 15 | 10 | +0 | +4.5221 | -0.310059 |
| cliff | DQN | Native | 8503 | 21 | 10 | +9.26578 | +5.38233 | -0.9773 |
| cliff | DQN | Native | 8504 | 19 | 8 | +0 | -3.61058 | +0.229229 |
| cliff | DQN | Native | 8505 | 11 | 2 | +0 | -0.397346 | +0.681859 |
| cliff | DQN | Native | 8506 | 15 | 12 | -10.2668 | -0.932558 | -0.0571586 |
| cliff | DQN | Controls | 8501 | 5 | 4 | +0 | +0 | +0.038487 |
| cliff | DQN | Controls | 8502 | 14 | 9 | +0 | +3.08674 | -0.0655527 |
| cliff | DQN | Controls | 8504 | 4 | 3 | +0 | +0 | -0.168077 |
| cliff | DQN | Controls | 8505 | 10 | 1 | +0 | -1.54965 | +0.703571 |
| cliff | DQN | Controls | 8506 | 16 | 10 | +0 | +0.469567 | -0.28095 |
| cliff | Frozen | Native | 8501 | 7 | 0 | +0 | +0 | +0.00593993 |
| cliff | Frozen | Native | 8502 | 5 | 0 | +0 | +0 | -0.00134173 |
| cliff | Frozen | Native | 8503 | 11 | 2 | +0 | -1.95263 | -0.025428 |
| cliff | Frozen | Native | 8504 | 11 | 1 | +0 | +0 | -0.00600333 |
| cliff | Frozen | Native | 8505 | 4 | 1 | +0 | +0 | -0.0018321 |
| cliff | Frozen | Native | 8506 | 12 | 2 | +0 | +0 | -0.0258144 |
| cliff | Frozen | Controls | 8501 | 7 | 0 | +0 | +0 | +0.000797471 |
| cliff | Frozen | Controls | 8502 | 1 | 0 | +0 | +0 | -0.00383956 |
| cliff | Frozen | Controls | 8503 | 6 | 1 | +0 | +0 | +0.00117441 |
| cliff | Frozen | Controls | 8504 | 6 | 0 | +0 | +0 | +0.00360946 |
| cliff | Frozen | Controls | 8505 | 7 | 1 | +0 | +0 | -0.0130012 |
| cliff | Frozen | Controls | 8506 | 17 | 3 | +0 | +0 | -0.0155934 |
| cliff | Oracle | Native | 8501 | 8 | 8 | +0 | +0 | -2.70819e-06 |
| cliff | Oracle | Native | 8502 | 4 | 4 | +0 | +0 | -0.000530011 |
| cliff | Oracle | Native | 8503 | 7 | 7 | +0 | +0 | +1.32422e-06 |
| cliff | Oracle | Native | 8504 | 13 | 13 | +0 | +0 | -1.3883e-06 |
| cliff | Oracle | Native | 8505 | 17 | 17 | +0 | +0 | -3.07767e-05 |
| cliff | Oracle | Native | 8506 | 6 | 6 | +0 | +0 | -1.30001e-05 |
| cliff | Oracle | Controls | 8501 | 12 | 12 | +0 | +0 | -1.52975e-06 |
| cliff | Oracle | Controls | 8502 | 3 | 3 | +0 | +0 | -3.77551e-05 |
| cliff | Oracle | Controls | 8503 | 17 | 17 | +0 | +0 | -1.29008e-06 |
| cliff | Oracle | Controls | 8504 | 7 | 7 | +0 | +0 | +8.46513e-07 |
| cliff | Oracle | Controls | 8505 | 6 | 6 | +0 | +0 | -6.60135e-06 |

## Verify the Evidence

The [reviewer](review.py) rechecks the [intervention records](../../../../measurements/index.md#q-learning) and the [primary records](../../../../measurements/index.md#q-learning) using the Python standard library. Each archive preserves all 1,024 losses, final legal action values, policy scores, network fingerprints, and parameter gap summaries. The full final parameter arrays are unavailable for independent recomputation of those summaries.

```sh
d=crates/bench/compare/training/quality/targets
python3 -BS "$d/review.py"
python3 -BS "$d/test_review.py"
python3 -BS "$d/review.py" --witness cliff Oracle 8502
```

The SHA-256 digests refer to the published protocol and both uncompressed JSONL files. The protocol in the worker package omitted the comma after `Q error` in the final paragraph. Its digest was `dd87b6d51e536aa603382f18d53a966a1c8fc8574ccfbf187bc3395bc370e93c`. The published text retains the original loss wording.

```text
cd88f6ba750e54055d954b981cc23877df6aee8391922b2f0447d1d750ed02d1 protocol.md
f3e10cb3324ed25f0c0449808912b5a24562643b6f0106cd72ba29e9f360680a ../runs.jsonl
356eab2325520fe388c2f04425b242da88867c3c7e92980ab3a64d7bb5b42b75 runs.jsonl
```

## Reproduce

Use the candidate executable from the [short control experiment](../../supervised/controls/guard/control/README.md#reproduce-on-one-a16) and the [JAX environment](../README.md) from the long replay. Run from the project root on an idle A16. Use a fresh directory for `out`. Both collectors must use the same `worker`.

```sh
d=crates/bench/compare/training/quality
py=crates/bench/compare/.venv/bin/python3
"$py" -B "$d/run.py" "$worker" "$out/primary.jsonl"
"$py" -B "$d/targets/collect.py" "$worker" "$out/targets.jsonl"
python3 -BS "$d/targets/review.py" --primary "$out/primary.jsonl" --raw "$out/targets.jsonl"
```

With the original two JSONL files, add `--readme` to check the published digests and tables. Add `--create` to rebuild a missing intervention archive.
