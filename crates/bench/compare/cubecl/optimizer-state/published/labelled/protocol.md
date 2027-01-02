# Can a Recorded Training Group Resume Adam?

Use the [published optimizer bridge](../README.md) in a disposable source tree. Keep the locked registry dependencies. Run the same implementation on supervised regression, categorical labels, and an indexed policy with legal masks and value labels. Use the recorded losses of the existing learners. No new network, gradient, or optimizer kernels enter the experiment.

## Invariants

Start with an ordinary learner. Reject a missing or inconsistent optimizer history before publishing anything. A valid learner must have a positive shared Adam clock and both moments for each parameter. Adopt this state once. Keep the original optimizer until a complete group succeeds.

Use both fixed and changing examples. Select a preloaded group by index and supply one rate per step. A successful transaction must produce the same losses, model, and subsequent ordinary update as continuing with the original learner at the same rates. Use the existing [supervised tolerance](../../../../../../burn/src/supervised/tests.rs). Check the Adam clock, moments, and a checkpoint round trip. Exercise two different group lengths. Preserve a model snapshot across later replays.

Test the failure of a later update in a group, a rate outside the admissible range, and an invalid group index. The previous state must remain usable. Rerun a valid group on the same recording and compare with a reference that skipped the failed calls.

## Limits

Run on the A16 with one test thread. This first test covers ownership and numerical behavior. It cannot promote a new backend, establish a speed advantage, or validate arbitrary user models. The experiment needs a host read on adoption. A future latency comparison must charge it separately and include the publication of independent weights and optimizer state at the end of every group.
