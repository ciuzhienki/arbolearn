# Cost of a Streaming Average in the DQN Example

Measure the optional [CPU path](../../../../../burn/examples/average.rs) against the final policy of the same learner. The primary outcome is the relative elapsed time through the first two legal score rows. Use a 10% overhead tolerance for planning on this small example. Report descriptive timings from one warmed process on a shared host. No result establishes cold start, larger model, or accelerator performance.

## Matched Work

Use the default features, CPU backend, and release profile. Fix the model dimensions at 2 by 16 by 3, the seed at 11, and the same ordered batch of four transitions. Run 96 Double DQN updates with Adam at 0.01, discount 0.9, and target copies every seven updates. The reference trains with no history. The alternative reads the online learner after steps 32 through 96 in increments of eight. Accumulate one vector in double precision and divide once. Import the result into a separate model to obtain a policy snapshot. Never change the training weights or optimizer during a read.

Exclude initialization, preparing the batch, checkpoint recovery, checks, and printing. Retain the training learner during both measurements. Measure training through the optional mean, building the policy including any import and temporary learner construction, and returning the first scores. The sum of these three times is the **ready time**. Then measure 64 additional predictions of the same two states. Exclude them from ready time. Report the total including these predictions divided by 65 as a separate amortized cost. Backend synchronization may shift work between components.

Use the ordinary tests to check the offline mean and recovery. Obtain reference scores once with both example paths before timing. Check every first prediction against those reference scores and compare the final online weights within each pair.

## Order and Summary

Use the following command from the repository root through [the collector](review.py). Record the source digest, toolchain, architecture, and initial load average where available. Do not pin the processor or set its frequency.

```sh
RAYON_NUM_THREADS=1 cargo test --offline --locked --release --manifest-path crates/burn/Cargo.toml --example average -- --exact tests::timed_training --ignored --nocapture --test-threads=1
```

Record eight warmup pairs followed by 64 measured pairs. Keep the first eight out of the summaries. Each adjacent block of two pairs contains both orders. Alternate blocks between ABBA and BAAB with A the final policy. For each block divide the sum of the two ready times with averaging by the corresponding sum without averaging. Report the median percentage change over the 32 blocks.

For this single primary comparison use the tenth and twenty-third sorted changes as an order statistic interval. Under independent continuous blocks with a common median its coverage is 97.99%, from twice the lower binomial tail through nine successes in 32 fair draws. Describe the interval as below tolerance if the upper limit is below 10%, above tolerance if the lower limit exceeds 10%, and otherwise inconclusive. Serial dependence, thermal variation, and interruptions can invalidate that coverage. Include both order summaries and the worst individual pair. Treat component and amortized times as descriptive.

Run one formal collection. Stop on any failed check or changed source. Preserve partial attempts and report failures. Never repeat to obtain a narrower interval or a more favorable result. Later reproductions remain separate.
