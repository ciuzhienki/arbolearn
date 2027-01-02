# Does an extra name change primitive search?

## Frozen intervention

Use the [commitment experiment](../option-commitment/protocol.md) as a mechanism study. Reuse its frozen skill, task definitions, training observations per fit, stationary 64-step estimates, 16-visit recurrent searches and exact 64-primitive scoring. Repeat the ten tasks on two untouched panels, blocks 221–228 and 229–236. A separate dry-near and slippery-cliff smoke at block 239 precedes them. No exclusions, tuning, or reruns with substituted blocks. Any failed check stops the panel.

Every added ID is an explicit duplicate of an atomic command in both the model and execution, available exactly where the source skill could start. No invocation of a real option belongs to this equivalence class. Compare two labels on each fit. One duplicates right, the first source command. The other rotates left, down and up by (block − 221) modulo three, continuing across the boundary. All tasks and both labels share the fit seed within a block. Keep the label series separate. They cannot supply independent replications of one another.

| Arm | Enabled slots | Weight on the duplicated physical action |
| --- | --- | --- |
| P | Four primitives | 1 |
| W | Four primitives | 2 |
| S | Five including the alias | ½ + ½ |
| X | Five including the alias | 1 + 1 |
| R | X, with the alias masked at the root only | 1 at the root, 1 + 1 inside |
| C | Project S onto one representative per marked class at every state | 1 |

All other legal primitives have weight 1. Outside the start set all arms use P locally. Weights are relative. Make W by summing X's weights onto the same representatives as C. Verify that member laws are exactly identical including reward, discount and successors. Require C and P to agree at every root on the full action reports, plays, first-cut survivors and inference row counts. This is a consistency check on known redundant IDs. Agreement does not imply that collapsing unmarked actions or estimating equivalence from a finite log is safe.

## Contrasts and controls

For each arm cache the recommendation at every observed nonterminal key. Use only the training model until all recommendations have been frozen. At each root inspect final Q, visits and the two actions that survived the first cut. With 16 visits and no proofs, four candidates finish with counts 2, 2, 6, 6 and five with 1, 1, 1, 6, 7. Require these counts and preserve both finalists as a bit mask. Keep recommendations on the original labels and map the alias to its primitive for exact evaluation.

For every task, panel and label report expected discounted return J, paired contrasts, sample standard errors over the eight blocks, improvements, losses and worst cases. Use the previous event tolerance of 1e−10 × (1 + |baseline J|). Keep all cases including ties. Do not combine reward magnitudes across tasks.

- X − P is the overall duplicate effect. W − P changes class weight only. S − P preserves class mass and splits the representation. X − W − S + P measures their interaction.
- R − P keeps the four original root candidates and changes the interior. X − R changes root availability with a common interior. Masking keeps the relative priors of the four primitives. The latter contrast includes every consequent allocation and readout change.
- As fixed-tree diagnostics, choose the maximum final Q over all visited slots, then over the two first-cut survivors, breaking equal Q by the lower slot ID. Follow with actual play. Decompose X − R into the difference in unrestricted Q policies, the change from imposing the survivor filter, and the remaining play change. Each term uses exact returns from reset. A Q readout changes no visits and makes no prediction about the outcome of reallocating visits.
- Compare first-cut survivors, physical action changes and recurrent work. A duplicate taking two finalist slots is one physical finalist. Do not infer a change in J from differences at rarely visited roots.

Count root visits equally. Search work, scoring, fit costs and controls remain separate. This is an experiment about representation sensitivity. It makes no policy improvement guarantee, generalization claim on unseen environments or recommendation to give any action additional mass.
