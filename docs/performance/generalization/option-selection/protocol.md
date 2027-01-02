# Landmark discovery with repeated state keys

## Freeze before running

Test whether detours during exploration create too many skill boundaries, preventing the existing fit from identifying useful multi-step commands. Use only existing Skills::discover, one free slot (4), Skills::validated and the options transfer example as the deployment policy. Change only the set of junctions proposed by the discovery step.

- O uses the original landmark discovery.
- E detects alternative entrances and departures on a loop-erased traversal of each positive demonstration. At the current key leave by the last recorded departure and repeat from the next key. Stop on reaching the final key.
- K detects alternative entrances as in E, but detects different departing commands on the complete positive demonstration as in O.

All three keep the original support counts for arrivals, and every real endpoint nomination. A candidate must still be reached on two positive demonstrations. Keep every original demonstration including negative gains, every recorded action, ordering, retry, outcome and endpoint in the scoring and fitting pass. Reversal of demonstration order must agree. Preserve all raw and selected results including empty libraries.

## Cases

The first panel uses new blocks 241 to 256 and the repeat uses 257 to 272. Block 279 is a separate smoke. All tasks share the seed base 100000 times block within a fit. Never substitute a missing seed or select a new candidate on this panel.

Use ten tasks with 64 primitive steps and 0.97 discount. Five stochastic tasks are standard four-by-four and eight-by-eight FrozenLake with success 1/3, open and middle-hole two-row lakes with success 0.9, and slippery CliffWalking. Two deterministic controls are dry four-by-four FrozenLake and CliffWalking. Three more deterministic controls explicitly require return journeys.

- The key task has two approach moves followed by a junction. Move 1 at the junction collects a key and moves to its room. Move 0 returns with the key. Move 0 at the junction opens the exit with reward one only with the key. Every other action except the prescribed approach ends the episode with zero. All live states allow both commands.
- With visible possession the two junctions have distinct state keys. With hidden possession the skill receives the same observation key at both visits. The teacher knows possession. This checks whether erasing the return can remove a useful boundary in the presence of memory aliasing.
- The harvest task uses the same approach. Move 0 from the junction earns one and moves to the harvest site. Move 0 there returns to the junction. Other moves terminate without reward. Harvesting can repeat for the rest of the horizon. Returning to the original junction is valuable even with full observations.

## Evidence and decision

Use a privileged teacher on the true source model, as in the existing transfer example. Use value iteration with tolerance 1e−9, cap 2048, as the bootstrap for a 16-visit recurrent MCTS with zero root noise and centered chance rewards. Fit the same three controllers from its first 16 separate episode seeds per task. Score each path with Demonstration::from_rows against the exact uniform return from reset, with zero terminal or time-limit bootstrap. Projection into skill keys applies only to the collected paths and deployed observation. The learner and validator never see the teacher's values or hidden keys.

Use the same 256 fresh episode seeds starting at base + 10000 for the paired Validation in each arm against uniform return. Every physical step consumes one fallback draw in all arms. Choose no parameters on these observations. Score raw and validated controllers with Audit::value under exact primitive dynamics from reset, with a running bit and uniform fallback, after selection. A missing skill uses uniform fallback. Record the full decision maps, controls, training work, launch keys, policy and goal counts. Panels and tasks stay separate. Report per-task effects versus O before and after validation, sample paired SE across the 16 blocks, signs beyond 1e−10 × (1 + |J of O|), worst losses, and the number of validation mistakes. Deterministic controls establish semantics and give no additional independent evidence.

A candidate is relevant to the default only when each panel shows a positive mean after validation on both stochastic task families and at least one task in each family has an exact one-sided paired sign probability below 0.05/20 in both panels (two candidates, five tasks, two panels), with no similarly significant reverse result. The sign calculation conditions on non-ties and assumes exchangeable signs under the null. A deterministic control loss or removal of required return evidence also prevents promotion. Keep the negative results and do not tune against them. The study concerns discovery on the same source tasks, with fresh validation, not transfer to previously unseen dynamics.
