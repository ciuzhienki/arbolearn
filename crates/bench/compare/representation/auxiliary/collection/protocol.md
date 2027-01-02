# Does the Student Need Labels on Its Own States?

The [first comparison](../README.md) found high imitation accuracy on random trajectories without reliable control. Freeze this follow-up before drawing new data. Following [dataset aggregation](https://proceedings.mlr.press/v15/ross11a.html), query the teacher on states visited by a student. This is one additional collection round. It uses an approximate search teacher with access to the full public state.

## Design

Use the [same tasks, input views, actions, and planning settings](../protocol.md) in eight blocks per task with new seeds s = 37,000,000 + 10,000t + 100b. All collections start from eight independent runners. Draw one runner seed per lane in order from the stream specified below. Collect 128 steps per lane for training and 64 per lane for diagnostics. Keep task limits and earlier terminals. Reset after each boundary. Never bridge episodes. Keep rows in lane order and in time order within a lane.

* Use stream s for the first 1,024 uniform transitions. Generate teacher labels from s + 1. A label always means the recommended action on the current observation.
* Fit the feature scale on those 1,024 inputs only. Use the same frozen scale in training, diagnostics, and deployment. Initialize the same 4 × 32 × C network with seed s + 2 for each view. Train the policy by cross entropy and Adam with rate 0.001 and shuffled batches of 32 for eight epochs from s + 3. Save the entire optimizer state.
* From the same new runner streams s + 4, obtain three second sets of 1,024 transitions. **Uniform** repeats the random behavior. **Student** executes the frozen first policy. **Teacher** executes the original search on each encountered state. For Uniform and Student ask the same teacher for recommendations with root seeds from s + 5. For Teacher reuse the action from that search. Avoid relabeling that set. The teacher always sees the full state. Students see exactly their input view.
* Continue each fit from the saved optimizer using both sets. Shuffle the 2,048 rows for eight epochs from s + 6. Keep the same initial data in the first half. Each arm uses 2,048 training labels, 2,048 real transitions, 768 updates, and 24,576 sampled rows. The second collection strategies consume different inference work. Count teacher transitions, teacher roots, and student decision rows separately.

## Evaluation

Compare the initial policy and each final policy with the MCTS action on 512 fresh uniform states from s + 7 and 512 fresh states visited by the initial policy from s + 8. Draw teacher root seeds from s + 9 and s + 10 respectively. These diagnostics use neither training rows nor the deployment starts. In each view all fits see the same diagnostic rows. Report accuracy and cross entropy. Do no selection on either set.

Run each frozen policy and MCTS on 32 common fresh starts with s + 11. Record every reward and length. Use the undiscounted return Student minus Uniform as the primary contrast separately by task and view. Compare Teacher with Uniform and with Student as controls. Report the eight paired block differences with their mean and standard error. Report gains and losses on individual starts as descriptive counts. Keep every failure. Judge by real reward after charging for data, teacher calls, and training. Better diagnostic accuracy alone cannot select an acquisition rule.
