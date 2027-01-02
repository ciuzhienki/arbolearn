# Skip Value Completion on the First Halving Visits

**Use the faster route for standardized halving.** For complete games with 8 or 32 visits and single requests, the primary timing measure fell by 7.3% on x86-64 and 8.2% on AArch64. This measure gives each setting equal weight within a block. Adding the timed windows instead gives savings of 6.0% and 6.8%, respectively. The two engines made the same moves, obtained the same outcomes and used the same number of model rows. This changes the cost of the existing search. It adds no tuning parameter and makes no claim about playing strength.

## Why the Ordering Holds

The [allocator](../../../../../../src/search/_root/_quota.rs) first minimizes newly assigned visits among eligible survivors. On the first pass, an action with no new visit may still have a stored value from an earlier search, a cancelled request, or a cycle. The [change](candidate.patch) checks every touched root edge. If any of those has a zero new count, the original scoring path runs. When the check succeeds, every survivor with a zero new count lacks a stored edge. They all receive the same missing value. The ordinary eligibility check still enforces saturation and the quota.

This argument needs the actual [comparison rule](../../../../../../src/search/_root/_ranking.rs). For equal finite values, standardized ranking compares the original draws directly and breaks ties by edge. A scale of zero takes exactly that branch, even with signed zeros. Adding an arbitrary common shift to rounded scores would lose that property. The Gumbel transform keeps the original route. The shortcut also excludes admission, later phases, distinct proof bounds and non-finite values on the inspected inputs. A positive minimum or empty choice falls back to ordinary scoring.

Decision [priors](../../../../../../src/search/_requests.rs) are finite single-precision inputs checked during [resolution](../../../../../../src/search/_backup.rs). Their positive weights sum in double precision. With at most a 32-bit number of edges this cannot overflow. Missing values use the [finite weighted mean](../../../../../../src/root/_mean.rs). The [regression](../../../../../../tests/halving_opening.rs) covers masked and tied priors, cancellation, opposite extreme returns, and retained statistics.

## Results

| Check | Processor | Revised / Reference | Median Interval | Blocks Below 0.97 | Highest Case Median |
| --- | --- | ---: | ---: | ---: | ---: |
| Reference against itself | x86-64 | 0.9993 | 0.9936 to 1.0047 | - | 1.0070 |
| Synthetic | x86-64 | 0.8407 | 0.8386 to 0.8429 | 24/24 | 1.0181 |
| Reference against itself | AArch64 | 1.0000 | 0.9990 to 1.0012 | - | 1.0013 |
| Synthetic | AArch64 | 0.8431 | 0.8423 to 0.8447 | 24/24 | 1.0137 |
| Complete games | x86-64 | 0.9275 | 0.9223 to 0.9323 | 23/24 | 0.9793 |
| Complete games | AArch64 | 0.9177 | 0.9150 to 0.9224 | 24/24 | 0.9949 |
| One executable with a switch | x86-64 | 0.9298 | 0.9272 to 0.9329 | 24/24 | 0.9880 |

The [synthetic protocol](protocol.md) required equal audit transcripts on 7,168 starts per processor. The collectors compared 2,903,717 and 2,903,882 words respectively before timing. The [game protocol](games.md) required equal trajectories in all four repeats. The two main runs and the [switch check](switch.md) each used 1,440 games per repeat. Across these three disjoint sets one repeat covered 171,534 moves and 6,837,503 evaluated rows. The archives retain block digests and counts. Exact trajectory checks ran inside the collectors. Repeating them requires a fresh run.

The [matrix](../../../../measurements/samples.md) (`matrix.tsv`) gives each setting, its membership in the primary comparison, and median microseconds per root or game. Its ratio uses the paired windows before aggregation. Dividing two marginal medians can give a different number. Each block has equal weight and so does each primary case within a block. Ranks 7 and 18 cover the median with probability 97.73% for independent continuous blocks. Real clocks can correlate across blocks. The [summary](../../../../measurements/samples.md) (`summary.tsv`) reports the one-sided sign probabilities. Both architectures had to pass the timing and adverse-case limits together. No per-case superiority tests determined adoption.

As a descriptive check, include all ten game settings and sum elapsed time across repeats. This gives more weight to expensive searches. Savings fall to 4.48% on x86-64 and 3.30% on Arm. The corresponding switch figure is 3.06%. To reconstruct both sums from each game file, use columns 6 plus 9 for the outer duration and 7 plus 8 for the inner duration. Swap them if column 5 is one. Divide the sum of the revised durations by the reference sum. Restrict column 1 to cases 0 through 3 for the primary subset.

The largest synthetic slowdowns were on the unchanged Gumbel rule. They stayed below 2%. On a second x86-64 guest, both settings used the same compiled function with a runtime flag. Its result makes an explanation based entirely on code placement unlikely. The flag itself costs time and exists only in this check. In the Othello rollout case, the median ratio varied from 0.892 in the first build to 0.961 with the switch and 0.973 on Arm. The builds and hosts both differed. Each warmup game warmed only the first of six move buffers. The randomized order helps distribute the cost of growing other buffers. These design limits and shared hosts make fine differences hard to interpret. At 128 visits the smallest whole-game saving was 0.51% on AArch64 Othello. Expensive model inference, many pending requests, or extensive reuse may leave little time to save.

## Cost and Reproduction

[Work totals](../../../../measurements/samples.md) (`costs.tsv`) count starts and game work for one repeat. Timed nanoseconds sum all four windows and exclude warmup. Each run occupied one pinned logical CPU. Build and process times in seconds include the following separate charges.

| Stage | Wall (Intel) | CPU (Intel) | Wall (Arm) | CPU (Arm) |
| --- | ---: | ---: | ---: | ---: |
| Compile libraries and probe | 59.293 | 86.145 | 73.08 | 82.16 |
| Audit, self-comparison and synthetic runs | 47.569 | 47.559 | 24.01 | 23.99 |
| Compile game adapters and link | 19.410 | 35.738 | 14.01 | 25.22 |
| Complete games | 18.666 | 18.663 | 10.39 | 10.38 |
| Build separate switch experiment | 35.633 | 52.825 | - | - |
| Run switch experiment | 18.544 | 18.537 | - | - |

The x86-64 guests each reported two logical CPUs on [HW8](../../../../measurements/hardware.md). The Arm guest had four [HW1](../../../../measurements/hardware.md) cores with glibc 2.43. We used Rust 1.101.0 and LLVM 23.1.8. The Arm builds ran on x86-64 with the Rust GNU Linux Arm target and Zig 0.17.1 targeting glibc 2.31. Builds used optimization level three. No physical host utilization was available.

Run `python3 -BS crates/bench/compare/compute/width/opening/test_opening.py` offline. Run `scripts/test/compute opening` for [record](records.sha256) verification and independent reconstruction of the three result tables. A new collection needs no archive. Prepare the source on each Linux machine with Rust, GNU patch, Bash, Python 3.11 or newer, and `taskset`.

~~~sh
mkdir -p archives/lab
work=$(mktemp -d "$PWD/archives/lab/opening.XXXXXXXX")
python3 -BS scripts/measurements.py sources --study compute-opening --output "$work/source"
cd "$work/source"
d=bench/compare/compute/width/opening
bash "$d/repeat.sh" "$role" "$cpu" "$work/$role"
~~~

Set `role` to `x86`, `arm`, or `switch`, and `cpu` to an available logical CPU on that machine. The [repeat script](repeat.sh) builds natively and checks all input hashes. Keep the two x86-64 runs on separate machines. Assemble the `x86` and `arm` output directories under one new `$data` directory and place `switch.tsv` under `$data/x86`. From the exported source tree run the following command with a new output path.

~~~sh
python3 -BS "$d/review.py" --records "$data" --fresh "$data/results"
~~~

The Arm audit, self-comparison, and synthetic timings start at indices 3000000, 4000000, and 5000000. The Arm extension fixed these separate ranges before collection. New times, code addresses, and executable hashes will vary. The [input inventory](inputs.sha256) binds the reference library. The [first lock](source.sha256), [game lock](games.sha256) and [switch lock](switch.sha256) identify the code and protocols in their order of use. These local locks have no independent time attestation.
