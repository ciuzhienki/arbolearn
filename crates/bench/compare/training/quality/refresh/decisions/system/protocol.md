# CPU Replay Cost and Recovery

Use the same three tasks, feature dimensions, batch sizes, learning rate, and discount as the [decision experiment](../protocol.md). Run one process per host with `RAYON_NUM_THREADS=1`. This timing recipe documents the measurement. It is separate from the blind policy experiment.

Prepare the data outside the timer with replay seed 4387001. Time a single conversion to CPU replay and grouped action rows. Reuse it across all model seeds. Warm up all four paths on seed 4497000, then measure seeds 4497001 through 4497012. Rotate the first path for every seed. Each path trains Double DQN from the same seed for 1,024 Huber steps, width 127, with target copies every 14 steps.

- **Reference** uses the existing CPU replay fit.
- **Rebuild** reconstructs the replay and groups and starts a new CPU run.
- **Reuse** starts the same run on the immutable prepared plan.
- **Resume** restores the run after each group of 64 steps, except at the end. The 15 restarts include off-cycle boundaries. They are in memory and preserve Adam, the target network, and the replay offset.

Check every update and both final models for identical bits across the four paths within a host. Save the final loss bits for a cross-host comparison. Report median elapsed time and median within-seed ratios. The setup and fit timers exclude generating the problem, initializing model parameters, and checking equality. The table does not include disk recovery costs.
