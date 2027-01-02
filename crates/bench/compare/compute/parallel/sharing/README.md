# Share Only the Prediction

The [single-file example](sharing.rs) wraps a pure batched predictor in `driver::Evaluator`. Pass that evaluator to `GameModel::new`. On each call, the adapter sends one state per distinct key in first-occurrence order and restores the original row order. The game still plays every requested action, keeps each reward and discount, and handles terminals. The trees keep separate visits and random streams.

Two players negotiate a contract. Three starting observations have legal lists of lengths three, two, and two. One action settles immediately. The six other edges reach just two distinct reply states. The one-step sweep therefore submits **three initial and seven recurrent requests** with or without sharing. The predictor always sees the three initial rows. Sharing reduces its live reply rows from six to two. A batch limit of one removes all reuse. The tests also compare noisy search statistics, training targets, actions, and random state. These are exact counts for this fixture. There is no timing claim.

## When to Use It

For a frozen Burn game evaluator, pass a closure calling `snapshot.predict(states)`. The key author must guarantee identical decoded estimates, including legal action order, slot mapping, priors, and player coordinates. Include the relevant rules, schedule, history, and feature context. A game's Markov key alone need not identify the encoder's input. Returning `None` keeps that row distinct. The temporary map never crosses calls or model updates.

Use only deterministic, independent predictions. A shape change can alter floating-point rounding on some backends. Bypass the adapter for batch-dependent normalization, stochastic inference, or a backend without the required numerical consistency. Returning `None` for a few rows still changes their neighbors when other rows share. The adapter does not forward proofs. A prediction error or a wrong result count leaves the output empty, so the driver reports an evaluation count error. Preserve a more detailed diagnostic inside the predictor if needed.

The device package already supports whole-edge reuse through `BatchedModel::search_cached` when the parent key and action determine the entire response. The two contracts here can give different payments for the same reply. Sharing the whole edge under a reply key would lose that difference. Hashing and copying predictions can also cost more than another cheap evaluation.

## Test

Use a root library built with the default features. Set `lib` to its existing `.rlib` path, or run `cargo build --offline --lib` for a fresh checkout.

```sh
set -eu
g=crates/bench/compare/compute/parallel/sharing
mkdir -p archives/lab
w=$(mktemp -d "$PWD/archives/lab/sharing.XXXXXXXX")
rustc --edition=2024 --test "$g/sharing.rs" \
  --extern "arbolearn=${lib:-target/debug/libarbolearn.rlib}" -o "$w/unit"
"$w/unit" --test-threads=1
```
