# Compare the two continuations after an option decision

This protocol precedes the new implementation and the first use of transfer blocks **93–100**. The [previous comparison](protocol.md) found that remaining time alone failed its deployment test. On the deterministic near-hole corridor, a rightward move from the start with 24 steps left improves uniform continuation by about 0.00001528. With the existing skill available afterwards, the same local comparison loses about 0.004048. A positive advantage under one tail policy can have the wrong sign under another.

## Hypothesis and frozen rule

Represent each observed key by an idle and a running state. Both states can draw a uniform primitive and transition to idle. At a learned start, the idle state can instead execute the skill command and transition to running. A running state can do the same wherever the source permits continuation. Preserve the legal primitive menu, initiation set, goals, task discounts, reward units and 64-step primitive deadline. A fallback draw leaves the controller idle even when it happens to match the skill command.

Construct these alternatives from **one empirical snapshot**. Use 64 full-expansion backups with discount 0.97 and zero terminal values. At each remaining horizon choose the command only when it strictly beats one uniform draw followed by optimal future decisions in this restricted model. Put fallback first on ties. Both permitted commands at a key have the same outcomes and continuation irrespective of the incoming mode. Source eligibility still determines whether that command is available. There is no confidence threshold, score margin or additional fitting parameter.

The hypothesis is that carrying the running bit in the continuation will remove the deterministic near-hole regression. Optimizing this restricted problem can amplify errors in an estimated model. The deployment check therefore uses exact target scores **after** independent validation.

## Comparisons and resource limits

Replay blocks **85–92** and hold out **93–100**. Use the same ten tasks per block and the same seed offsets as the [first protocol](protocol.md). Each case shares 4,096 training episodes, the empirical counts, the source skill and the 256 paired validation seeds. A missing legal pair triggers the original first-visit fallback for all arms. Freeze all candidates before using the scoring model.

Each arm compares its proposal against uniform play and the unchanged source by paired mean, in that tie order. The arms never compete against one another. Report all three arms for every case.

- `fixed` evaluates a command with 64 steps left under uniform continuation.
- `clock` uses the actual remaining horizon under uniform continuation.
- `continuation` uses the actual remaining horizon and future skill decisions.

Require both replay controls to match the previous [held-out archive](../../../../crates/bench/measurements/index.md#general-transfer-countdown). Check identities, counts and decisions exactly. Compare numeric scores within `1e-11 * (1 + abs(old) + abs(new))`. Verify ties, continuation without initiation and the deterministic near-hole mechanism independently of learned estimates.

The cost diagnostic excludes validation and scoring. It times shared collection and fitting once, and records each proposal construction including its own model snapshot. Reverse construction order on alternate blocks. The augmented model has at most two copies of each state and at most two action slots per copy. It receives no extra interaction.

## Criteria

Use the [original decision rule](protocol.md) on blocks 93–100 with `fixed` as primary control. The candidate must introduce no selected loss, lose no positive selection, reduce total losses or increase total positive selections, and avoid a decline exceeding two paired standard errors on any task. Keep the original reporting tolerance of `1e-10 * (1 + abs(uniform))`. Also report the same comparisons against `clock`. The mechanism test requires the mean **proposal** gain on the deterministic near-hole task to recover at least the fixed control's gain within reporting tolerance.

Keep all failures and do not promote a method based on an improved training-model score, a single task, or recovery of the deterministic example alone.

```sh
cargo test --release --example options -- countdown
cargo build --release --example options
bin=target/release/examples/options
"$bin" --estimate-continuation > continuation-replay.csv
"$bin" --estimate-continuation-held > continuation-held.csv
"$bin" --estimate-continuation --timing > continuation-timing.csv
```
