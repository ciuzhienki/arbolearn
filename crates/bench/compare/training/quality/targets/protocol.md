# Does Target Refresh Amplify Numerical Differences?

The [long replay](../protocol.md) produced a different greedy policy on CliffWalking in an early comparison. This diagnostic follows that observation. Reuse all three tasks and six seeds. It is a paired intervention on existing data, with no new test population.

Hold the initial network, replay, 1,024 updates, optimizer, and device boundary fixed. Add two runs per task and seed.

- **Frozen** runs DQN with one target refresh immediately after the final update. Every bootstrap uses the same initial network. The first seven updates should match ordinary DQN on each backend. Check this before comparing later differences.
- **Oracle** regresses to fixed optimal action values from the exact model, rounded to f32. This removes both bootstrap feedback and sampled target noise. The model still trains with the same features, actions, and squared loss. This uses privileged information. It does not represent a deployable alternative with unknown dynamics.

Run the same Rust, native JAX, and JAX with matched optimizer controls as in the long replay. Keep all training scores and failures. Use the [same tolerances](../protocol.md) and verify equal initial predictions, legal actions, and sampled data. Compare the frequency and step of first loss discrepancies, final Q and parameter discrepancies, changes in the greedy policy, Q error, and return. Inspect both directions of change for each task. The main comparison is Frozen against ordinary DQN, paired by seed. The second intervention asks whether even fixed labels exhibit a discrepancy or a poor policy. Neither comparison identifies an individual floating-point instruction. Freezing a bootstrap also changes what the learner can predict.
