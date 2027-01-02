# Greedy Policy Stability

After 35 Double DQN updates, **all 96 runs had lower Q error, yet 36 earned less than their initial policy** when starting uniformly over live states. At 512 updates every run had improved that average. Three still earned less from the environment's own start. Each task used the same 32 held-out seeds. The original benchmark reused a seed for initialization and replay. A separate experiment exchanged initial weights between paired seeds.

A [separate paired replay experiment](replay/README.md) changes the sample stream, target schedule, and action evaluation. A one-step expansion using the observed dynamics improved average return in 95 of 96 short runs, with 12 losses from the reset state.

The [earlier CPU comparison](../combined.md#check-memory-startup-and-policy-quality) found this failure on all three tasks with seed 41. Burn and JAX agreed on the greedy actions. Replaying this seed on the CPU showed how the policies changed after 35 updates. On lake, the choice at state 8 changed from up to left and the reset return fell to zero. On cliff, the number of states choosing a fall rose from six to eight. On inventory, the new policy ordered nothing at all 13 stock levels. The study below tests how often losses recur on other seeds.

The [state-by-state analysis](reach/README.md) separates the effect of changing a greedy action from the effect of changing which states the controller visits. On Inventory, a single change at empty stock kept the controller there for much longer.

A [follow-up on new seeds](acceptance/README.md) checks whether independent validation can identify a better checkpoint for the reset state.

## Return Curves

The [Rust evaluator](../../../../../crates/burn/bench/q_control/problem.rs) scores a greedy action at every live state in the original shuffled legal order. It computes expected return over 256 transitions with discount 0.95. The uniform mean gives each live state equal starting probability. The start score uses the environment's reset state. Each entry below averages 32 seeds with the original initialization.

| Task | Start Distribution | Initial | 35 Updates | 128 Updates | 512 Updates | Maximum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lake | Uniform | 0.0910 | 0.1431 | 0.2194 | 0.2384 | 0.2989 |
| Lake | Reset | 0.0088 | 0.0378 | 0.0762 | 0.0985 | 0.1805 |
| Cliff | Uniform | −107.525 | −66.544 | −55.564 | −8.906 | −6.257 |
| Cliff | Reset | −453.124 | −348.951 | −143.750 | −14.861 | −9.733 |
| Inventory | Uniform | −2.908 | −3.161 | 6.257 | 10.196 | 11.212 |
| Inventory | Reset | −2.164 | −2.470 | 6.875 | 10.748 | 11.793 |

The [manifest](../../../../../crates/bench/measurements/samples.md) (`manifest.json`) records the maximum at this horizon. Starting with zero continuation values, apply 256 [optimal Bellman updates](../../../../../src/rl/mdp/_lookahead.rs) over the exact transitions. Read the reset state's value or average over the live states. At 512 updates, the mean gains closed 71% of the initial gap on lake, 97% on cliff, and 93% on inventory. Only 3, 1, and 0 policies, respectively, came within 1e-8 of the maximum uniform mean.

## Risk of Losing Return

Each cell counts policies below their own initial return out of 32. The first count uses uniform starts and the second uses reset. The [summary](../../../../../crates/bench/measurements/samples.md) (`summary.csv`) gives these counts under the prefix `linked` and the exchanged weights under `swapped`. It also gives ties and drops from the previous checkpoint. These frequencies describe the tested seeds. Zero observed losses cannot guarantee improvement on a new seed.

| Task | 35 Updates | 128 Updates | 512 Updates |
| --- | ---: | ---: | ---: |
| Lake | 8 / 6 | 0 / 4 | 0 / 2 |
| Cliff | 12 / 3 | 2 / 1 | 0 / 0 |
| Inventory | 16 / 19 | 2 / 7 | 0 / 1 |

Q RMSE weights each legal state and action pair equally against converged optimal Q values. Greedy return depends on the ordering of actions and how often the policy visits each state. An error that flips one choice at a frequently visited state can outweigh gains on many actions the policy never takes.

The [trajectories](../../../../../crates/bench/measurements/index.md#burn-cpu-stability) preserve both good and bad starts. Select rows with equal data and model seeds for the following cases.

* **Lake.** Seed 149486046 started at zero uniform mean and reached 0.256. Seed 1906329669 started highest at 0.164 and reached 0.282. Seed 883381393 reached the maximum reset return of 0.1805 at 128 updates. At 512, the actions at states 0 and 2 had changed to up. Play stayed in the top row and the reset return fell to zero. Across seeds, 12 uniform means fell between 128 and 512 updates, 11 despite lower Q RMSE.
* **Cliff.** Seed 1920096044 had the lowest initial uniform mean. Its scores were −998.36, −58.87, −988.46, and −6.90. Seed 1751968684 started among the best at −20 and ended at −17.68. Seed 480976161 switched from walking into a wall to stepping off the cliff on every reset. Its reset scores were −20, −2000, −20, and −20 while Q RMSE improved at every checkpoint. After 512 updates, 18 policies reached the goal from reset. The remaining 14 looped at a cost of one per step.
* **Inventory.** Seed 601707272 improved from the lowest initial reset return of −17.98 to 9.30. Seed 1815890372 started highest at 10.69 and scored 3.32, 8.82, and 9.15 after training. Its Q RMSE fell from 10.44 to 1.66. After 35 updates, 22 policies ordered nothing at zero stock, trapping the system there. By 512 updates none did.

## Does Sharing a Random Stream Matter?

The [problem generator](../../../../../crates/burn/bench/q_control/problem.rs) draws the action order, features, and replay samples from a stream that the [network](../../../../../crates/burn/src/_network.rs) restarts for its weights. The study used one x86-64 CPU worker, batch size 17, hidden width 31, learning rate 0.004, and a target refresh every eight updates. Each fit began with an empty optimizer and used the same replay prefix for a given data seed.

For each pair of seeds `a` and `b`, the four fits used data seed first and weight seed second. The final return contrast was `(ab + ba - aa - bb) / 2`. Both sides used each replay and weight vector once. Each seed pair supplied one contrast for each task, checkpoint, and metric. The 16 pairs shared across tasks and checkpoints gave 576 fits. The pilot on seeds 41 and 42 contributed another 36 fits and stayed out of the tests.

Exchanging weights gave 37, 3, and 0 losses in uniform mean at 35, 128, and 512 updates. The reset counts were 29, 9, and 1. Each count is out of 96 task and seed combinations. All 576 fits lowered Q RMSE relative to initialization. The [paired analysis](stability.py) uses two-sided sign tests on the 16 independent contrasts for uniform and reset returns at each checkpoint. Ties stay in the denominator. All 18 Holm-adjusted probabilities were 1, and all simultaneous 95% median intervals included zero. Several intervals were wide, especially on cliff. These data leave meaningful effects possible and cannot isolate the influence of the feature draws from that of replay sampling.

## Check the Archive

Run from the repository root. The first command uses only Python's standard library and the repository's shared statistics. It checks the trajectory digest, the planned combinations, and the saved summary.

```sh
study=docs/performance/burn/cpu/stability
python3 -B -S "$study/stability.py"
```

Each policy starts with `a` to preserve leading zeroes. Each following digit is an action ID, in increasing live-state order. The live states are 0, 1, 2, 3, 4, 6, 8, 9, 10, 13, and 14 on lake, 0 through 36 on cliff, and 0 through 12 on inventory.

An ordinary CPU worker verified all 816 saved policies, including initial policies, to absolute tolerance 1e-8 for both returns. The verifier places a unique maximum at each saved action in the worker's own legal order and calls `score`. These synthetic scores cannot reproduce the original Q RMSE or losses. No training or JAX installation is needed for this check.

```sh
cargo build --locked --release --manifest-path crates/burn/Cargo.toml \
    --features cpu-fast,mlp-plan --example q_control
bin=crates/burn/target/release/examples/q_control
python3 -B -S "$study/stability.py" --program "$bin"
```

## Repeat the Training Study

In a disposable source copy, apply the [experiment patch](model-seed.md) to the benchmark example. The [driver](study.py) supplies `model_seed` only when exchanging weights. The original 41/41 pilot at 35 updates reproduced the earlier x86 replay digests and scores on all three tasks. The driver checks the initial weights, replay prefixes, overlapping loss sequences, greedy decisions, and the occupancy decomposition of each change in mean return.

Run this block from the repository root. It prints the temporary directory containing the patched build and both CSV files. The source changes are reversed on exit.

```sh
(
    set -eu
    study=docs/performance/burn/cpu/stability
    out=$(mktemp -d)
    echo "$out"
    git apply --check "$study/model-seed.md"
    git apply "$study/model-seed.md"
    trap 'git apply -R "$study/model-seed.md"' EXIT
    cargo build --locked --release --manifest-path crates/burn/Cargo.toml \
        --target-dir "$out/target" --features cpu-fast,mlp-plan --example q_control
    bin="$out/target/release/examples/q_control"
    python3 -B -S "$study/study.py" "$bin" > "$out/trajectories.csv"
    python3 -B -S "$study/stability.py" --input "$out/trajectories.csv" \
        --program "$bin" > "$out/summary.csv"
)
```

The manifest identifies the measured executable and lists the seeds in experiment order. The pilot and the held-out fits are both in the trajectory table. Only the held-out fits enter the summary. Rebuilding with a different compiler or processor can change floating-point reductions and even the greedy choice near a tie. Keep the new output separate when comparing it with the archive.
