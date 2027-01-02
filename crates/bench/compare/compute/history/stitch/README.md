# Learning from Matching Successors

**Stop at development and retain the current defaults.** With every state and action in each batch, a single backward pass saved frozen-network calls over the selected one-step control only on Relay. On that delayed-reward task the mean fell at both stops against the separately tuned control. With both methods restricted to period 1 the comparison reversed. On dense Recovery the later mean was higher, though eight of 20 histories lost return. Three histories had severe losses at the earlier stop. Neither task cleared the [screen](../../../../measurements/samples.md) (`screen.tsv`). Validation and the two test panels stayed closed.

## Returns on New Positions

D uses ordinary one-step Double targets. T extends each target by at most one matching edge. J continues as far as possible. The match requires the same task, stage, position, condition, and legal actions, and a row taking the pre-update greedy action. A missing match ends the extension with a Double backup. In dense batches J evaluates that fixed policy in a sampled transition table. Any gain can reflect both longer propagation and the absence of bootstrapping.

Each row uses 20 paired histories and the [fixed choices](../../../../measurements/samples.md) (`selection.tsv`) from 12 other histories. Returns average over every starting stage and condition at eight new positions. The two stops share weights and observations up to the earlier stop. P solves an empirical model and interpolates between ordered anchors. It exploits extra structure and needs a transition table. It provides a reference for tasks that expose those coordinates.

| Task | Batch | Steps | D | T | J | P | J Losses vs D | Severe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Dense | 48 | 0.975531 | 0.972354 | 0.973805 | 0.976807 | 7 | 3 |
| Recovery | Dense | 96 | 0.978419 | 0.983624 | 0.983939 | 0.987257 | 8 | 0 |
| Relay | Dense | 48 | 0.384947 | 0.389463 | 0.378872 | 0.394520 | 11 | 4 |
| Relay | Dense | 96 | 0.395290 | 0.396580 | 0.390608 | 0.398638 | 13 | 2 |
| Recovery | Sparse | 48 | 0.973371 | 0.978138 | 0.977091 | 0.976807 | 6 | 1 |
| Recovery | Sparse | 96 | 0.981810 | 0.982805 | 0.983263 | 0.987257 | 8 | 0 |
| Relay | Sparse | 48 | 0.378852 | 0.379131 | 0.375812 | 0.394520 | 13 | 0 |
| Relay | Sparse | 96 | 0.393570 | 0.392058 | 0.389878 | 0.398638 | 11 | 1 |

The [paired changes](../../../../measurements/samples.md) (`pairs.tsv`) count losses beyond 1e−10. A severe loss reaches 0.025. For dense Recovery the mean change across both stops was +0.001897 with paired standard error 0.002350. Offsets 15, 18, and 20 each lost at least 0.025 at step 48, above the limit of two histories. For dense Relay the change was −0.005379 with standard error 0.003770 against D and −0.008282 against T. Four histories lost severely against D. Two of the four did so at both stops. The number of affected histories remains four. On sparse Relay at step 96, offset 2 returned 0.340763 with J against 0.394925 with D.

Every three updates the two arrangements consume exactly the same observations. Sparse batches take three independent draws for a single action at each state. Dense batches take one draw per action. A shared successor can carry the same noise into many labels. Count the whole history as one replicate. The [policy matrix](../../../../measurements/samples.md) (`policies.tsv`) includes the mean over training starts, stage-zero returns, regret, action order, and gap errors. Its misses count histories at least 0.025 below the exact optimum.

D, T, and J each selected one learning rate and readout for both stops. In dense batches J has no target-period choice. The main controls D and T could tune among four periods. The D1, T1, and J1 rows restrict every method to period 1 and the same six choices. Under this restriction, J gained 0.002195 and 0.001331 over D1 on dense Relay. D instead selected period 7 with rate 0.032 and a uniform parameter mean. J lost to that stronger choice. The L and U suffixes in the matrix indicate the common fixed settings from the [protocol](protocol.md). These are development results on two calibrated task laws, with no independent confirmation of a winner.

## Cost

The following [times](../../../../measurements/samples.md) (`costs.tsv`) in milliseconds per 96-step fit sum online inference, target assembly, frozen inference, transition packing, and updates. All rows use the selected methods. Times exclude shared sampling, layout, readout, and audit. The matched share is the fraction of live edges with an available match under J. The last two columns count frozen-network input states after deduplication within each update.

| Task | Batch | D | T | J | Matched | D Inputs | J Inputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recovery | Dense | 13.17 | 13.30 | 12.41 | 100% | 0 | 0 |
| Relay | Dense | 16.03 | 15.82 | 14.73 | 100% | 4,788.3 | 0 |
| Recovery | Sparse | 13.50 | 13.49 | 13.85 | 33.53% | 1,779.0 | 1,183.4 |
| Relay | Sparse | 16.05 | 15.58 | 16.28 | 33.50% | 4,764.1 | 3,172.6 |

On dense Recovery, D selected period 1. Both D and J reused online projections, made zero frozen-network calls and copied the target 96 times. The 0.76 ms difference came mostly from online inference and the timed updates. These measurements do not isolate the cost of copying. J spent 1.14% of dense Relay core time on matching and target assembly. On sparse Relay it reduced target inputs by one third but still needed 96 calls. These shared-host clocks support no claim of a speedup. The `layout96_ns` column repeats a single cost for the complete tape at both stops. Sampling appears once in the [panel accounts](../../../../measurements/samples.md) (`panels.tsv`). Planner times separately cover counting and solving at each stop, including interpolation in the latter.

A deployed policy uses one 227-parameter MLP. Each training method retains its own optimizer and target. One requested mean needs an additional 227 running f64 sums. J needs temporary space linear in the batch for the index and reverse pass. The experiment retained all 96 batches and two running sums to share data and measure both stops. Repeated logical choices reuse the same physical fit.

Across both tasks the worker generated 829,440 fresh transitions, applied 208,512 optimizer steps to 28,235,520 rows in 2,172 fits, and made 79,252 target copies. Selection shared 311,040 additional observations. Four single-threaded processes on a private host [HW2](../../../../measurements/hardware.md) used 32.88 child CPU seconds and 1.57 coordinator CPU seconds during 9.33 seconds of collection. This yields 92.3% CPU utilization in those windows and 9.6% with the same numerator over 89.41 seconds from provisioning request to shutdown. Transfers, command gaps, and 11.74 seconds of remote audit were outside collection. The largest child reached 73,116 KiB. Peak child memory spans each coordinator's lifetime and cannot be added across workers.

## A Check on Shared Noise

After the screen we derived a diagnostic for a dense batch with independent layered draws. Fix the policy before sampling and assume exact continuation scores under that policy. Compare labels for two different actions at the same state. Conditional on the two sampled successors, the expected J difference equals the D difference. Matching successors cancel exactly. With different successors the remaining variance comes from the difference between the next layer's two random condition values. Thus total variance gives

`Var(J difference) = Var(D difference) + d² Pr(different successors) Var(next J condition difference)`.

T uses the next D condition difference in the last term. [A separate calculation](noise.py) enumerates the joint outcome tables and checks both means and variances against the recursion. Compare the optimal and second actions under the exact optimal policy, giving both anchor layouts equal weight. On Relay the mean variance rose from 0.07921 for D to 0.09941 for T and 0.12260 for J. Yet the probability of reversing the two labels **fell** from 29.08% to 26.06% and 23.48%, counting ties at half weight. Thus the variance of a single label difference does not determine its reversal rate. This calculation can neither establish nor rule out a role for variance in the final policy.

The identity concerns labels only. Huber regression can change the fitted value when errors exceed one. On the first dense Relay tuning history, pooling three rates at period 1 across the [witness updates](../../../../measurements/samples.md) (`witnesses.tsv`), 164 of 5,940 D residuals and 234 of 5,940 J residuals exceeded one in magnitude. The observations share outcomes and model states. Their counts do not identify a training mechanism. A common hidden shock, mixed versions, or action choices correlated with future outcomes can invalidate the conditional mean argument.

## Reproduction

Run ordinary tests and the later mathematical check without archives. To verify the measurement, restore the eight [record files](records.sha256) under `records/` in the [measured source tree](../../../../measurements/README.md). Review fails on missing evidence. It checks the [lock](../../../../measurements/samples.md) (`lock.tsv`), exact sample order, coverage, clocks and selected configurations, and the first history's labels and readouts for every configuration in each panel. The largest scalar forecast discrepancy was below 0.00000056.

```sh
g=crates/bench/compare/compute/history/stitch
python3 -BS "$g/test_stitch.py"
python3 -BS "$g/noise.py"
python3 -BS "$g/review.py" --records "$g/records"
```

Fresh training needs the same measured sources and cached dependencies. The original run used Rust 1.101.0 with the default Burn CPU and search features, Linux x86-64, glibc 2.39, and Python 3.12.3. Equal-length neutral diagnostic paths replaced local paths in the remote executable. The new executable, clocks, and archive bytes can differ. Deterministic tables and [observation digests](observations.sha256) must agree. Other floating-point reductions can break this check.

```sh
set -euo pipefail
g=crates/bench/compare/compute/history/stitch
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/stitch-repeat.XXXXXXXX")
export CARGO_TARGET_DIR="$w/target" CARGO_BUILD_JOBS=2 CARGO_NET_OFFLINE=true
python3 -BS "$g/build.py" "$w/build"
python3 -BS "$g/review.py" --build "$w/build" --records "$w/records" --workers 4
python3 -BS "$g/review.py" --records "$w/records" --retrained
```
