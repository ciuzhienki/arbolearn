# Which Experiences Survive

Use [`Replay`](../../src/rl/_replay.rs) for the newest experiences. Use [`Reservoir`](../../src/rl/_replay/_retention.rs) for a bounded sample of a stream whose length can be unknown. Both grow on demand and lend stored items to the learner. The reservoir needs only a capacity and the caller's random stream. It leaves the default replay and trainer unchanged.

## Separate Admission from Training Draws

```rust
use arbolearn::{rl::{Admission, Reservoir}, rng::Rng};
use std::num::NonZeroUsize;

let mut rows = Reservoir::new(NonZeroUsize::new(64).unwrap());
let mut admission = Rng::new(27);
let mut training = admission.fork();
for row in 0..2048 {
    match rows.offer(row, &mut admission) {
        Admission::Kept { slot, evicted } => {
            assert_eq!(rows.get(slot), Some(&row));
            // Recycle any displaced storage in evicted.
            assert!(evicted.is_none() || row >= 64);
        }
        Admission::Rejected(item) => assert_eq!(item, row),
    }
}
let batch = rows.sample_distinct(&mut training, 32).unwrap();
assert_eq!(batch.len(), 32);
```

`offer` gives every item unit weight. `offer_weighted` accepts a positive `NonZeroU64` such as a completed visit count. Each offer consumes one draw, including during warmup and rejection. Repeated offers of equal content are separate items. An admitted row keeps its slot until eviction. Training uses `sample` with replacement or `sample_distinct` without replacement, both uniform over **current slots**. Holding separate random streams keeps the surviving rows unchanged when the update schedule changes.

The [priority trainer](details/scheduling.md#sample-stored-transitions) retains the newest rows and varies training probabilities. To combine weighted retention with separate training counts, keep a [`VisitSampler`](../../src/root/_visits.rs) alongside the reservoir. On `Kept`, append a count on first use or call `set(slot, count)` on replacement. Leave counts alone on rejection. Importance correction for these draws alone cannot undo selection into storage.

Slots have no temporal order. Compute [return targets](adaptive-returns.md) before offering individual rows. For recurrent inputs, store a complete episode or contiguous block as one item, such as `Reservoir<Replay<Transition<...>>>`. Bound the block lengths separately. Only the inner buffer has `sequence`, so an eviction cannot splice two histories. Equal weights on blocks give equal probabilities to blocks, even when their lengths differ.

To resume, save the capacity, `offered()` including rejections, every `entries()` pair in slot order, and both random streams with `Rng::state`. Preserve all bits of each arrival time. Restore with `Reservoir::from_entries(capacity, offered, entries)` and `Rng::from_state`. The stored count must equal the smaller of the offer count and the capacity. For example, restoring a one-slot sample of two offers into two slots would guarantee admission to the third offer. The size check rejects that change. Drawing fresh times for surviving rows would discard their selection history.

## Use the Search Ranking

For positive mass `m` and a uniform draw `u` in the open unit interval, keep the smallest times `t = -ln(u) / m`. Applying `-ln(t)` gives `ln(m) + Gumbel`, the ranking for [root candidate selection](../../src/search/_root.rs). With independent continuous draws, the set follows [sampling without replacement](https://proceedings.mlr.press/v97/kool19a.html), proportional to the weights remaining at each draw. Equal weights give a uniform subset. For several slots the inclusion probability generally differs from the normalized weight times capacity.

The [root tournament](../../src/root/_tournament.rs) tracks the largest retained time. A new offer with the same time leaves the resident in place. Counts convert to `f64`, so large adjacent counts can coincide. The one-time build costs linear work when the buffer fills. A replacement takes logarithmic work and a rejection constant work. The lower bound `-ln(u) >= 1 - u` skips most logarithms in a long stream. The [unit tests](../../src/rl/_replay/_retention/_tests.rs) check agreement at adjacent floating-point values, the ranking on mixed weights, and the distribution of subsets.

## Compare Historical Coverage with Recency

The [stream test](../../tests/retention.rs) runs 128 seeds with 2,048 binary observations each. The stationary stream has independent fair draws. Early positives occupy the first 1/32 of the stream. Late positives occupy only its last quarter. The weighted intervention uses count 16 for a positive and 1 otherwise. It shares every arrival draw with the uniform reservoir. The table reports root mean squared error of the retained positive fraction against the actual full history and against the current positive probability.

| Slots | Stream | History, FIFO | History, Uniform | History, Weighted | Current, FIFO | Current, Uniform | Current, Weighted |
|---:|---|---:|---:|---:|---:|---:|---:|
| 31 | Stationary | 0.0851 | 0.0916 | 0.4524 | 0.0865 | 0.0920 | 0.4509 |
| 31 | Early | 0.0313 | 0.0307 | 0.3010 | 0 | 0.0418 | 0.3312 |
| 31 | Late | 0.7500 | 0.0767 | 0.6045 | 0 | 0.7438 | 0.1634 |
| 127 | Stationary | 0.0407 | 0.0432 | 0.4414 | 0.0417 | 0.0432 | 0.4399 |
| 127 | Early | 0.0313 | 0.0152 | 0.2417 | 0 | 0.0340 | 0.2727 |
| 127 | Late | 0.7500 | 0.0376 | 0.5833 | 0 | 0.7427 | 0.1712 |

With 31 slots, FIFO retained an early positive in zero streams. Uniform retention kept one or more in 72 of 128 streams and weighted retention did so in all 128. With 127 slots the counts were 0, 126, and 128. Weighting improved rare-event coverage while biasing the stored frequencies. FIFO had the lowest current error in all three fixtures. The task determines which objective matters. These tests measure data retention, with no claim about final policy performance.

## Cost per Offered Row

On one AArch64 core, the release test includes construction, 262,144 integer offers, and destruction. Each pair below gives median and P95 nanoseconds per offer over 21 runs. Weighted offers give every sixteenth row count 16. The rest have count 1. FIFO avoids the extra random draws, arrival keys, and tournament.

| Slots | FIFO | Uniform Reservoir | Weighted Reservoir |
|---:|---:|---:|---:|
| 31 | 3.76 / 3.89 | 6.27 / 6.33 | 6.36 / 6.72 |
| 1,024 | 3.75 / 3.81 | 7.42 / 7.48 | 7.52 / 7.87 |
| 8,191 | 3.71 / 3.79 | 13.07 / 13.48 | 13.35 / 13.81 |

```sh
cargo test -p arbolearn --release --no-default-features --features rl --test retention -- --include-ignored --nocapture --test-threads=1
```
